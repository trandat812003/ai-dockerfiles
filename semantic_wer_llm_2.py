"""Align ref/predict bang rapidfuzz (Levenshtein), LLM cham tung cum loi: loai + muc do (major / minor / ignore).

    python semantic_wer_llm.py gigaspeech2-vi_test.csv
    python semantic_wer_llm.py gigaspeech2-vi_test.csv --backend none --limit 200   # khong can GPU

Ra: <ten>_semantic_llm.csv (moi cau 1 dong), <ten>_semantic_llm_errors.csv (moi cum loi 1 dong).
Moi cau co muc_do = loi nang nhat trong cau (major > minor > ignore; correct = khong co loi).
"""
import argparse
import collections
import csv
import json
import re
import sys

from rapidfuzz.distance import Levenshtein
from tqdm import tqdm

from wer import jiwer_transform_vi

TYPES = ["number", "datetime", "code_switch", "proper_noun", "vietnamese_word", "filler", "normalization"]
SEVERITIES = ["major", "minor", "ignore"]

SYSTEM = """You evaluate errors made by a Vietnamese automatic speech recognition (ASR) system.
The reference sentence (ref) and the ASR output (predict) have been word-aligned. Each request contains ONE error span:
- ref, predict: the two full sentences (lowercased, punctuation removed), given as context
- kind: sub = substitution (misrecognized), del = deletion (missed), ins = insertion (extra words)
- ref_seg: the correct segment in ref (empty for ins); hyp_seg: the segment the ASR produced (empty for del)

Classify "type" by the content of the erroneous segment:
- number: digits, quantities, ordinals, phone numbers, decimals, percentages, units of measure, money
- datetime: dates, months, years, times of day, days of the week
- code_switch: English/foreign words inserted into a Vietnamese sentence, abbreviations/acronyms (ceo, vtv, usb, facebook)
- proper_noun: Vietnamese names of people, places, organizations, brands
- vietnamese_word: ordinary Vietnamese words
- filler: filler words, hesitations, meaningless repetitions (à, ờ, ừm, á, ha, cái cái...)
- normalization: both sides have the SAME MEANING and differ only in written form: "30%" vs "ba mươi phần trăm" vs "30 phần trăm", "8h" vs "8 giờ", "12/5" vs "mười hai tháng năm" vs "12 tháng 5", "wifi" vs "wi fi", "ok" vs "oke" vs "okay", "thủy" vs "thuỷ", "30 tỷ" vs "ba mươi tỷ" vs "30.000.000.000"

Severity "severity":
- major: important information is wrong/lost or the sentence meaning changes (wrong number, wrong date/time, wrong proper noun, English word turned into a different word, wrong keyword)
- minor: wrong, but a reader still understands the intended meaning (slight misspelling, wrong/missing function word that does not change meaning)
- ignore: does not affect meaning. normalization is ALWAYS ignore; filler is usually ignore

Return only JSON {"type": ..., "severity": ..., "reason": "<short explanation in English>"}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"enum": TYPES},
        "severity": {"enum": SEVERITIES},
        "reason": {"type": "string"},
    },
    "required": ["type", "severity", "reason"],
    "additionalProperties": False,
}

UNKNOWN = {"type": "?", "severity": "?", "reason": ""}


def sampling_params(max_tokens=256):
    from vllm import SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except ImportError:  # vLLM < 0.11
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              guided_decoding=GuidedDecodingParams(json=SCHEMA))


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


OP_COUNT = {"replace": "S", "delete": "D", "insert": "I"}


def align_spans(ref, hyp):
    """Align theo tu (Levenshtein cua rapidfuzz), gop cac opcode loi lien nhau thanh 1 cum
    (vd 'ba mươi phần trăm' -> '30%'). Moi cum dem so tu S/D/I dung nhu jiwer."""
    ref_t, hyp_t = ref.split(), hyp.split()
    spans = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ref_t, hyp_t):
        if tag == "equal":
            continue
        if spans and spans[-1]["re"] == i1 and spans[-1]["he"] == j1:
            sp = spans[-1]
        else:
            sp = {"rs": i1, "hs": j1, "S": 0, "D": 0, "I": 0}
            spans.append(sp)
        sp["re"], sp["he"] = i2, j2
        sp[OP_COUNT[tag]] += max(i2 - i1, j2 - j1)
    out = []
    for sp in spans:
        r, h = " ".join(ref_t[sp["rs"]:sp["re"]]), " ".join(hyp_t[sp["hs"]:sp["he"]])
        out.append({"kind": "sub" if r and h else "del" if r else "ins", "ref_seg": r, "hyp_seg": h,
                    "n_err": sp["S"] + sp["D"] + sp["I"]})
    return out, len(ref_t)


def word_error_rate(n_err, n_ref):
    return n_err / n_ref if n_ref else float(n_err > 0)


def run_llm(llm, keys, context, batch_size=2048):
    """keys: (kind, ref_seg, hyp_seg); context[key] = (ref, predict) cua cau dau tien co loi nay."""
    labels = {}
    pbar = tqdm(total=len(keys), desc="LLM cham loi", unit="loi", dynamic_ncols=True)
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        messages = [[{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": json.dumps(
                         {"ref": context[k][0], "predict": context[k][1],
                          "kind": k[0], "ref_seg": k[1], "hyp_seg": k[2]}, ensure_ascii=False)}]
                    for k in batch]
        # Qwen3.x mac dinh bat thinking; task nay khong can (template cu bo qua tham so nay)
        outputs = llm.chat(messages, sampling_params=sampling_params(), use_tqdm=False,
                           chat_template_kwargs={"enable_thinking": False})
        for k, o in zip(batch, outputs):
            obj = parse_json(o.outputs[0].text)
            ok = obj is not None and obj.get("type") in TYPES and obj.get("severity") in SEVERITIES
            labels[k] = {"type": obj["type"], "severity": obj["severity"], "reason": str(obj.get("reason", ""))} \
                if ok else {**UNKNOWN, "reason": "loi JSON"}
        pbar.update(len(batch))
        pbar.set_postfix(loi_json=sum(v["type"] == "?" for v in labels.values()))
    pbar.close()
    return labels


SENT_LEVELS = ["major", "minor", "ignore", "correct", "?"]


def sentence_level(spans):
    """Muc do cua ca cau = loi nang nhat; '?' neu co cum chua cham duoc."""
    sevs = {sp["severity"] for sp in spans}
    if "?" in sevs:
        return "?"
    return next((s for s in SEVERITIES if s in sevs), "correct")


def main():
    parse = argparse.ArgumentParser(description="Align + LLM cham loi: major / minor / ignore")
    parse.add_argument("csv_file")
    parse.add_argument("--ref-col", default="ref")
    parse.add_argument("--hyp-col", default="predict")
    parse.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parse.add_argument("--tensor-parallel-size", default=1, type=int)
    parse.add_argument("--max-model-len", type=int, default=4096)
    parse.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parse.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parse.add_argument("--max-num-seqs", type=int, default=32)
    parse.add_argument("--enforce-eager", action="store_true", help="Tat CUDA graph, tiet kiem ~1-2GB VRAM (cham hon)")
    parse.add_argument("--backend", choices=["vllm", "none"], default="vllm", help="none: khong goi LLM, chi align")
    parse.add_argument("--limit", type=int, help="Chi chay N dong dau")
    parse.add_argument("--top", type=int, default=15, help="So loi hien thi moi loai")
    parse.add_argument("-o", "--output", help="Mac dinh: <ten_file>_semantic_llm.csv")
    args = parse.parse_args()

    output_semantic = args.output or re.sub(r"\.csv$", "", args.csv_file, flags=re.I) + "_semantic_llm.csv"
    errors_output = re.sub(r"\.csv$", "", output_semantic, flags=re.I) + "_errors.csv"

    with open(args.csv_file, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for col in (args.ref_col, args.hyp_col):
            if col not in (reader.fieldnames or []):
                sys.exit(f"Thieu cot '{col}'. Cac cot hien co: {reader.fieldnames}")
        rows = [{"file_path": r.get("file_path") or r.get("filename") or str(i),
                 "ref": (r[args.ref_col] or "").strip(), "predict": (r[args.hyp_col] or "").strip()}
                for i, r in enumerate(list(reader)[:args.limit])]

    # 1. Align
    for r in tqdm(rows, desc="Align", unit="cau", dynamic_ncols=True):
        r["ref_norm"], r["predict_norm"] = jiwer_transform_vi(r["ref"]), jiwer_transform_vi(r["predict"])
        r["spans"], r["n_ref"] = align_spans(r["ref_norm"], r["predict_norm"])

    # 2. LLM cham: moi cap loi chi hoi 1 lan (kem cau dau tien lam ngu canh)
    context = {}
    for r in rows:
        for sp in r["spans"]:
            context.setdefault((sp["kind"], sp["ref_seg"], sp["hyp_seg"]), (r["ref_norm"], r["predict_norm"]))
    keys = list(context)
    print(f"{sum(len(r['spans']) for r in rows)} cum loi, {len(keys)} cap loi khac nhau")

    if args.backend == "vllm" and keys:
        from vllm import LLM
        print(f"Model: {args.model} (tensor_parallel_size={args.tensor_parallel_size})")
        llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype="bfloat16",
            enable_prefix_caching=True,
            seed=0,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            enforce_eager=args.enforce_eager,
            limit_mm_per_prompt={"image": 0, "video": 0},  # Qwen3.x da phuong thuc: bo vision encoder, chi dung text
        )
        labels = run_llm(llm, keys, context)
    else:
        labels = {k: UNKNOWN for k in keys}

    # 3. Muc do theo cau
    for r in rows:
        for sp in r["spans"]:
            sp.update(labels[(sp["kind"], sp["ref_seg"], sp["hyp_seg"])])
        r["n_err_base"] = sum(sp["n_err"] for sp in r["spans"])
        r["n_err_sem"] = sum(sp["n_err"] for sp in r["spans"] if sp["severity"] != "ignore")
        r["wer_base"] = word_error_rate(r["n_err_base"], r["n_ref"])
        r["wer_sem"] = word_error_rate(r["n_err_sem"], r["n_ref"])
        r["level"] = sentence_level(r["spans"])

    with open(errors_output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_path", args.ref_col, args.hyp_col, "kind", "ref_seg", "hyp_seg",
                    "type", "severity", "reason"])
        for r in rows:
            for sp in r["spans"]:
                w.writerow([r["file_path"], r["ref_norm"], r["predict_norm"], sp["kind"], sp["ref_seg"], sp["hyp_seg"],
                            sp["type"], sp["severity"], sp["reason"]])

    with open(output_semantic, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_path", args.ref_col, args.hyp_col, "wer_base", "wer_sem", "level"])
        for r in rows:
            w.writerow([r["file_path"], r["ref_norm"], r["predict_norm"], f"{r['wer_base']:.4f}", f"{r['wer_sem']:.4f}", r["level"]])

    n_ref = sum(r["n_ref"] for r in rows)
    n_base = sum(r["n_err_base"] for r in rows)
    n_sem = sum(r["n_err_sem"] for r in rows)
    print(f"WER base: {word_error_rate(n_base, n_ref):.2%}")
    print(f"WER sem : {word_error_rate(n_sem, n_ref):.2%}")
    print("Muc do cau:", dict(collections.Counter(r["level"] for r in rows)))


if __name__ == "__main__":
    main()
