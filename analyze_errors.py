"""Phan loai loi ASR tu file <ten>_semantic_llm.csv (output cua semantic_wer_llm.py).

    python analyze_errors.py gigaspeech2-vi_test_semantic_llm.csv
    python analyze_errors.py gigaspeech2-vi_test_semantic_llm.csv --model models/Qwen3.8-27B-FP8

Ra: <ten>_errors.csv (tung loi + loai + muc do) va in bang thong ke.
"""
import argparse
import collections
import csv
import json
import re

import jiwer
from tqdm import tqdm

from wer import jiwer_transform_vi

TYPES = ["ten_rieng", "so", "ngay_thang", "tieng_anh", "tieng_viet", "tu_dem", "chuan_hoa"]
SEVERITIES = ["nang", "nhe", "bo_qua"]

SYSTEM = """Bạn phân tích lỗi của hệ thống nhận dạng giọng nói (ASR) tiếng Việt.
Mỗi lỗi gồm: câu đúng (ref), đoạn đúng (ref_seg), đoạn ASR nhận ra (hyp_seg), và kiểu lỗi (sub = nhận sai, del = bỏ sót, ins = thêm thừa).

Phân loại "type" theo nội dung của đoạn bị lỗi:
- ten_rieng: tên người, địa danh, tổ chức, thương hiệu (kể cả tên nước ngoài)
- so: số lượng, số thứ tự, số điện thoại, số thập phân, phần trăm, đơn vị đo
- ngay_thang: ngày, tháng, năm, giờ, thứ trong tuần
- tieng_anh: từ tiếng Anh/nước ngoài chen vào câu tiếng Việt (code-switching), chữ viết tắt (vtv, usb)
- tieng_viet: từ tiếng Việt thông thường
- tu_dem: từ đệm, ngập ngừng, lặp từ (à, ờ, ừ, thì, là, cái, nó, mà...)
- chuan_hoa: hai bên cùng nghĩa, chỉ khác cách viết (vd "30 phần trăm" vs "30%", "3,5" vs "ba phẩy năm", "thủy" vs "thuỷ")

Mức độ "severity":
- nang: làm sai/mất ý chính của câu (sai tên, sai số, sai ngày, sai từ khoá, đổi nghĩa)
- nhe: sai nhưng người đọc vẫn hiểu đúng ý câu
- bo_qua: không ảnh hưởng nghĩa (từ đệm, khác cách viết)

Chỉ trả về JSON {"type": ..., "severity": ..., "reason": "<giải thích ngắn>"}."""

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


def sampling_params():
    from vllm import SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=256,
                              structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except ImportError:  # vLLM < 0.11
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=256,
                              guided_decoding=GuidedDecodingParams(json=SCHEMA))


def extract_errors(ref, hyp):
    """Loi theo cum (giu nguyen ca doan lien tiep, vd '30 phần trăm' -> '30%')."""
    ref, hyp = jiwer_transform_vi(ref), jiwer_transform_vi(hyp)
    ref_t, hyp_t = ref.split(), hyp.split()
    if not ref_t:
        return [("ins", "", hyp)] if hyp_t else []
    if not hyp_t:
        return [("del", ref, "")]
    # Gop cac chunk loi lien nhau thanh 1 cum
    spans = []
    for c in jiwer.process_words(ref, hyp).alignments[0]:
        if c.type == "equal":
            continue
        if spans and spans[-1][1] == c.ref_start_idx and spans[-1][3] == c.hyp_start_idx:
            spans[-1][1], spans[-1][3] = c.ref_end_idx, c.hyp_end_idx
        else:
            spans.append([c.ref_start_idx, c.ref_end_idx, c.hyp_start_idx, c.hyp_end_idx])
    errors = []
    for rs, re_, hs, he in spans:
        r, h = " ".join(ref_t[rs:re_]), " ".join(hyp_t[hs:he])
        errors.append(("sub" if r and h else "del" if r else "ins", r, h))
    return errors


def main():
    ap = argparse.ArgumentParser(description="Phan loai loi ASR bang LLM")
    ap.add_argument("csv_file", help="File <ten>_semantic_llm.csv")
    ap.add_argument("--ref-col", default="ref")
    ap.add_argument("--hyp-col", default="predict")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--tensor-parallel-size", default=1, type=int)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=32,
                    help="Qwen3.5+/3.8 ton state rieng moi cau: mac dinh vLLM 256 -> OOM tren 1x A100 40GB")
    ap.add_argument("--enforce-eager", action="store_true", help="Tat CUDA graph, tiet kiem ~1-2GB VRAM (cham hon)")
    ap.add_argument("--top", type=int, default=15, help="So loi hien thi moi loai")
    ap.add_argument("-o", "--output", help="Mac dinh: <ten_file>_errors.csv")
    args = ap.parse_args()

    output = args.output or re.sub(r"\.csv$", "", args.csv_file, flags=re.I) + "_errors.csv"

    # Uu tien cot da chuan hoa (<col>_norm), khong co thi dung cot goc
    errors = []  # (file_path, ref, kind, ref_seg, hyp_seg)
    with open(args.csv_file, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ref = r.get(f"{args.ref_col}_norm") or r[args.ref_col] or ""
            hyp = r.get(f"{args.hyp_col}_norm") or r[args.hyp_col] or ""
            for kind, rs, hs in extract_errors(ref, hyp):
                errors.append((r.get("file_path", ""), r[args.ref_col], kind, rs, hs))

    # Moi cap loi chi hoi LLM 1 lan (kem 1 cau lam ngu canh)
    uniq = {}
    for _, ref, kind, rs, hs in errors:
        uniq.setdefault((kind, rs, hs), ref)
    keys = list(uniq)
    print(f"{len(errors)} loi, {len(keys)} cap loi khac nhau")

    from vllm import LLM
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True, seed=0,
              max_num_batched_tokens=args.max_num_batched_tokens, max_num_seqs=args.max_num_seqs,
              enforce_eager=args.enforce_eager, limit_mm_per_prompt={"image": 0, "video": 0})  # Qwen3.x la model da phuong thuc, chi dung text
    messages = [[{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": json.dumps(
                     {"ref": uniq[k], "kind": k[0], "ref_seg": k[1], "hyp_seg": k[2]}, ensure_ascii=False)}]
                for k in keys]
    outputs = llm.chat(messages, sampling_params=sampling_params(),
                       chat_template_kwargs={"enable_thinking": False})

    labels = {}
    for k, o in zip(keys, outputs):
        try:
            labels[k] = json.loads(o.outputs[0].text)
        except json.JSONDecodeError:
            labels[k] = {"type": "?", "severity": "?", "reason": "loi JSON"}

    with open(output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_path", "ref", "kind", "ref_seg", "hyp_seg", "type", "severity", "reason"])
        for fp, ref, kind, rs, hs in tqdm(errors, desc="Ghi file", unit="loi"):
            lb = labels[(kind, rs, hs)]
            w.writerow([fp, ref, kind, rs, hs, lb["type"], lb["severity"], lb["reason"]])

    # Thong ke
    by_type = collections.Counter()
    by_type_sev = collections.Counter()
    pairs = collections.defaultdict(collections.Counter)
    for _, _, kind, rs, hs in errors:
        lb = labels[(kind, rs, hs)]
        by_type[lb["type"]] += 1
        by_type_sev[(lb["type"], lb["severity"])] += 1
        pairs[lb["type"]][(kind, rs, hs, lb["severity"])] += 1

    print(f"\n{'loai':<12}{'tong':>7}" + "".join(f"{s:>9}" for s in SEVERITIES))
    for t, n in by_type.most_common():
        print(f"{t:<12}{n:>7}" + "".join(f"{by_type_sev[(t, s)]:>9}" for s in SEVERITIES))

    for t, _ in by_type.most_common():
        print(f"\n== {t} (top {args.top}) ==")
        for (kind, rs, hs, sev), n in pairs[t].most_common(args.top):
            print(f"  {n:>4}  [{sev:<6}] {kind}  '{rs}' → '{hs}'")

    print(f"\nDa luu: {output}")


if __name__ == "__main__":
    main()
