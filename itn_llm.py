"""Convert ASR spoken-form text sang written-form (ITN - Inverse Text Normalization) bang vLLM.

Ho tro tu dong chon so GPU (tensor_parallel_size) va tu dong quantize theo VRAM:
  - Model da pre-quant (AWQ/GPTQ/FP8/BnB) -> load truc tiep.
  - Du VRAM cho BF16 -> chay native bfloat16 (khong suy hao).
  - Thieu VRAM BF16 -> tu dong chuyen FP8 (Marlin W8A16) hoac INT4 (bitsandbytes 4-bit).

Ho tro dinh dang file: .csv, .tsv, .jsonl, .json, .txt.
Mac dinh luu output cung thu muc voi file input: <ten_file>_itn.<ext>.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

from tqdm import tqdm

DEFAULT_SYSTEM_PROMPT = """You are an expert Inverse Text Normalization (ITN) engine for Vietnamese and bilingual Vietnamese-English ASR transcripts.

Your task is to convert spoken-form entities into standard written form while preserving EVERY other word, word order, and meaning strictly unchanged.

Normalization rules:
1. Numbers & quantities: "hai mươi lăm" -> "25", "một triệu năm trăm nghìn" -> "1.500.000", "ba phẩy mười bốn" -> "3,14", "ba mươi phần trăm" -> "30%".
2. Dates & times: "ngày mười lăm tháng ba năm hai nghìn không trăm hai mươi sáu" -> "ngày 15/03/2026" (or "15/03/2026"), "tám giờ rưỡi" -> "8h30", "mười bốn giờ mười lăm phút" -> "14h15".
3. Currency: "năm trăm nghìn đồng" -> "500.000 đồng", "hai triệu rưỡi" -> "2,5 triệu", "hai mươi đô la" -> "$20".
4. Phone numbers, IDs, codes: "không chín tám bảy sáu năm bốn ba hai một" -> "0987654321".
5. Units & measurements: "năm ki lô gam" -> "5 kg", "một trăm ki lô mét trên giờ" -> "100 km/h", "ba mươi bảy độ xê" -> "37°C", "hai trăm năm mươi sáu ghi ga bai" -> "256 GB".
6. Abbreviations, emails, URLs, English tech terms when clearly spelled/spoken (e.g. "a còng gi meo chấm com" -> "@gmail.com", "vê tê vê một" -> "VTV1").
7. Keep ordinary words like "một" in idioms/indefinite articles ("một chút", "một số", "một người", "một cái") in spoken word form when natural in Vietnamese.

STRICT constraints:
- Do NOT paraphrase, summarize, answer, explain, add, or delete words.
- Keep original casing/language of non-entity words unless standardizing proper abbreviations/units.
- If the sentence needs no normalization, return it EXACTLY as given.
- Return ONLY JSON: {"itn": "<normalized text>"}."""

SCHEMA = {
    "type": "object",
    "properties": {
        "itn": {"type": "string"},
    },
    "required": ["itn"],
    "additionalProperties": False,
}

CANDIDATE_TEXT_COLS = [
    "text",
    "transcript",
    "predict",
    "hyp",
    "hypothesis",
    "ref",
    "reference",
    "sentence",
    "utterance",
    "transcription",
]


def resolve_output_path(input_path: str, output_arg: str | None) -> Path:
    inp = Path(input_path)
    default_name = f"{inp.stem}_itn{inp.suffix}"
    if not output_arg:
        return inp.parent / default_name

    out = Path(output_arg)
    if output_arg.endswith(os.sep) or output_arg.endswith("/") or out.is_dir():
        return out / default_name
    return out


def read_config(model_path: str) -> dict:
    cfg_file = Path(model_path) / "config.json"
    if not cfg_file.is_file():
        return {}
    try:
        with open(cfg_file, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def estimate_weight_gib(model_path: str) -> float | None:
    """Tinh tong dung luong file weight (.safetensors / .bin) tren dia (GiB)."""
    p = Path(model_path)
    if not p.is_dir():
        return None
    files = glob.glob(str(p / "*.safetensors"))
    if not files:
        files = glob.glob(str(p / "*.bin"))
    if not files:
        return None
    total_bytes = sum(os.path.getsize(f) for f in files)
    return total_bytes / (1024 ** 3)


def detect_gpu_info() -> tuple[int, float]:
    """Tra ve (so_gpu, vram_nho_nhat_moi_gpu_GiB)."""
    import torch

    n = torch.cuda.device_count()
    if n == 0:
        return 0, 0.0
    vrams = [torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) for i in range(n)]
    return n, min(vrams)


def choose_tp(tp_arg: str, n_gpus: int) -> int:
    if tp_arg != "auto":
        tp = int(tp_arg)
        if tp > n_gpus:
            print(f"[WARN] Yeu cau tp={tp} nhung chi co {n_gpus} GPU -> giam xuong tp={max(1, n_gpus)}")
            return max(1, n_gpus)
        return max(1, tp)
    if n_gpus <= 1:
        return 1
    # Chon luy thua cua 2 lon nhat <= n_gpus (vd 2->2, 3->2, 4->4)
    tp = 1
    while tp * 2 <= n_gpus:
        tp *= 2
    return tp


def choose_quantization(
    quant_arg: str,
    model_path: str,
    cfg: dict,
    tp: int,
    per_gpu_gib: float,
    gpu_mem_util: float,
) -> tuple[str | None, str | None, str]:
    """Quyet dinh (quantization, load_format, reason) cho vLLM."""
    if quant_arg == "none" or quant_arg == "bf16":
        return None, None, "user chon BF16/none"
    if quant_arg == "fp8":
        return "fp8", None, "user chon FP8 (online)"
    if quant_arg == "bnb4":
        return "bitsandbytes", "bitsandbytes", "user chon BitsAndBytes 4-bit"

    # --quant auto
    if cfg.get("quantization_config"):
        qmethod = cfg["quantization_config"].get("quant_method", "pre-quantized")
        return None, None, f"model da duoc quant san ({qmethod})"

    weight_gib = estimate_weight_gib(model_path)
    usable_gib = tp * per_gpu_gib * gpu_mem_util

    if weight_gib is None:
        return None, None, "khong uoc luong duoc weight -> mac dinh BF16"

    # Tier 1: BF16 nguyen ban (chua it nhat 15% VRAM cho KV cache + activation)
    if weight_gib <= usable_gib * 0.85:
        return None, None, f"BF16 (~{weight_gib:.1f} GB) vua VRAM kha dung (~{usable_gib:.1f} GB)"

    # Tier 2: FP8 online (Marlin W8A16 tren A100 -> giam ~50% VRAM, nhanh & it suy hao hon INT4)
    est_fp8_gib = weight_gib * 0.52
    if est_fp8_gib <= usable_gib * 0.82:
        return (
            "fp8",
            None,
            f"BF16 (~{weight_gib:.1f} GB) vuot VRAM (~{usable_gib:.1f} GB) -> tu dong quant FP8 (~{est_fp8_gib:.1f} GB)",
        )

    # Tier 3: BitsAndBytes 4-bit online (~28-30% dung luong BF16, 27B-31B chi ~16-19 GB -> vua 1x A100 40GB)
    est_4bit_gib = weight_gib * 0.30
    return (
        "bitsandbytes",
        "bitsandbytes",
        f"BF16 (~{weight_gib:.1f} GB) & FP8 (~{est_fp8_gib:.1f} GB) vuot VRAM (~{usable_gib:.1f} GB) "
        f"-> tu dong quant INT4 BitsAndBytes (~{est_4bit_gib:.1f} GB)",
    )


def build_llm(args, cfg: dict, tp: int, quant: str | None, load_format: str | None):
    from vllm import LLM

    kwargs = dict(
        model=args.model,
        tensor_parallel_size=tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        enable_prefix_caching=True,
        seed=0,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )
    if quant:
        kwargs["quantization"] = quant
    if load_format:
        kwargs["load_format"] = load_format

    # Bo qua vision/audio encoder de tiet kiem VRAM voi model da phuong thuc (Gemma 4 / Qwen 3.5)
    mm_limits = {}
    if "vision_config" in cfg or "visual" in cfg:
        mm_limits["image"] = 0
        mm_limits["video"] = 0
    if "audio_config" in cfg:
        mm_limits["audio"] = 0

    if mm_limits:
        try:
            return LLM(**kwargs, limit_mm_per_prompt=mm_limits)
        except (TypeError, ValueError) as e:
            print(f"[INFO] Bo qua limit_mm_per_prompt ({e}), khoi tao lai vLLM...")

    return LLM(**kwargs)


def make_sampling_params(max_tokens: int):
    from vllm import SamplingParams

    try:
        from vllm.sampling_params import StructuredOutputsParams

        return SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            structured_outputs=StructuredOutputsParams(json=SCHEMA),
        )
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams

        return SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            guided_decoding=GuidedDecodingParams(json=SCHEMA),
        )


def parse_itn_json(raw: str, fallback: str) -> tuple[str, bool]:
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("itn"), str):
                val = obj["itn"].strip()
                return (val if val else fallback), True
        except json.JSONDecodeError:
            pass
    return fallback, False


def detect_text_col(fieldnames: list[str], requested: str | None) -> str:
    if requested:
        if requested not in fieldnames:
            sys.exit(f"Khong tim thay cot '{requested}'. Cac cot hien co: {fieldnames}")
        return requested
    for c in CANDIDATE_TEXT_COLS:
        if c in fieldnames:
            return c
    sys.exit(
        f"Khong tu dong do duoc cot van ban trong {fieldnames}. "
        "Hay truyen --text-col <ten_cot>."
    )


def load_input(input_path: Path, text_col: str | None, limit: int | None):
    ext = input_path.suffix.lower()
    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        with open(input_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            fieldnames = list(reader.fieldnames or [])
            col = detect_text_col(fieldnames, text_col)
            rows = list(reader)[:limit]
        texts = [(r.get(col) or "").strip() for r in rows]
        return ext, {"fieldnames": fieldnames, "col": col, "delim": delim, "rows": rows}, texts

    if ext == ".jsonl":
        rows = []
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        if not rows:
            return ext, {"col": text_col or "text", "rows": []}, []
        col = detect_text_col(list(rows[0].keys()), text_col)
        texts = [str(r.get(col) or "").strip() for r in rows]
        return ext, {"col": col, "rows": rows}, texts

    if ext == ".json":
        with open(input_path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            sys.exit("File .json phai la mot danh sach (list) cac object hoac string.")
        rows = data[:limit]
        if not rows:
            return ext, {"col": text_col or "text", "rows": [], "is_str_list": False}, []
        if isinstance(rows[0], str):
            return ext, {"rows": rows, "is_str_list": True}, [s.strip() for s in rows]
        col = detect_text_col(list(rows[0].keys()), text_col)
        texts = [str(r.get(col) or "").strip() for r in rows]
        return ext, {"col": col, "rows": rows, "is_str_list": False}, texts

    if ext == ".txt":
        with open(input_path, encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f][:limit]
        return ext, {"lines": lines}, [l.strip() for l in lines]

    sys.exit(f"Khong ho tro dinh dang '{ext}'. Ho tro: .csv, .tsv, .jsonl, .json, .txt")


def save_output(output_path: Path, ext: str, meta: dict, out_col: str, itn_texts: list[str]):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if ext in (".csv", ".tsv"):
        fieldnames = list(meta["fieldnames"])
        if out_col not in fieldnames:
            fieldnames.append(out_col)
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=meta["delim"])
            w.writeheader()
            for r, itn in zip(meta["rows"], itn_texts):
                r[out_col] = itn
                w.writerow(r)
        return

    if ext == ".jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for r, itn in zip(meta["rows"], itn_texts):
                r[out_col] = itn
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return

    if ext == ".json":
        if meta.get("is_str_list"):
            out_data = itn_texts
        else:
            out_data = []
            for r, itn in zip(meta["rows"], itn_texts):
                r[out_col] = itn
                out_data.append(r)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        return

    if ext == ".txt":
        with open(output_path, "w", encoding="utf-8") as f:
            for itn in itn_texts:
                f.write(itn + "\n")


def run_itn(llm, unique_texts: list[str], system_prompt: str, batch_size: int, max_tokens: int) -> dict[str, str]:
    results = {"": ""}
    non_empty = [t for t in unique_texts if t]
    sp = make_sampling_params(max_tokens)
    use_thinking_kwarg = True
    n_fallback = 0

    pbar = tqdm(total=len(non_empty), desc="Convert ITN", unit="cau", dynamic_ncols=True)
    for start in range(0, len(non_empty), batch_size):
        batch = non_empty[start : start + batch_size]
        messages = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ]
            for text in batch
        ]
        if use_thinking_kwarg:
            try:
                outputs = llm.chat(
                    messages,
                    sampling_params=sp,
                    use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False},
                )
            except TypeError:
                use_thinking_kwarg = False
                outputs = llm.chat(messages, sampling_params=sp, use_tqdm=False)
        else:
            outputs = llm.chat(messages, sampling_params=sp, use_tqdm=False)

        for src, out in zip(batch, outputs):
            itn, ok = parse_itn_json(out.outputs[0].text, fallback=src)
            if not ok:
                n_fallback += 1
            results[src] = itn

        pbar.update(len(batch))
        pbar.set_postfix(fallback=n_fallback)

    pbar.close()
    if n_fallback:
        print(f"[WARN] Co {n_fallback}/{len(non_empty)} cau parse JSON loi -> giu nguyen text goc.")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Convert ASR transcript sang ITN bang vLLM (tu dong quant theo VRAM GPU)."
    )
    parser.add_argument("input_file", help="Duong dan file input (.csv, .tsv, .jsonl, .json, .txt)")
    parser.add_argument(
        "--model",
        default="google/gemma-4-31B-it",
        help="Ten repo HuggingFace hoac duong dan model local (mac dinh: google/gemma-4-31B-it)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Duong dan file hoac thu muc output. Bo trong = luu cung cho voi file input (<ten>_itn.<ext>)",
    )
    parser.add_argument("--text-col", default=None, help="Ten cot/truong van ban input (bo trong = tu dong do)")
    parser.add_argument("--out-col", default="itn_text", help="Ten cot/truong ket qua ITN (mac dinh: itn_text)")
    parser.add_argument(
        "--quant",
        choices=["auto", "bf16", "fp8", "bnb4", "none"],
        default="auto",
        help="Che do quant: auto (tu chon theo VRAM), bf16, fp8, bnb4 (4-bit), none (mac dinh: auto)",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        default="auto",
        help="So GPU dung song song: 'auto' hoac so nguyen 1, 2, ... (mac dinh: auto)",
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--enforce-eager", action="store_true", help="Tat CUDA graph de tiet kiem ~1-2GB VRAM")
    parser.add_argument("--prompt-file", default=None, help="File .txt chua system prompt tuy chinh cho ITN")
    parser.add_argument("--limit", type=int, default=None, help="Chi chay N dong dau de test")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.is_file():
        sys.exit(f"Khong tim thay file input: {input_path}")

    output_path = resolve_output_path(args.input_file, args.output)
    system_prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8").strip()
        if args.prompt_file
        else DEFAULT_SYSTEM_PROMPT
    )

    ext, meta, texts = load_input(input_path, args.text_col, args.limit)
    unique_texts = list(dict.fromkeys(texts))
    print(f"[INFO] Doc {len(texts)} dong ({len(unique_texts)} cau khac nhau) tu {input_path}")
    print(f"[INFO] Output se luu tai: {output_path}")

    if not any(unique_texts):
        save_output(output_path, ext, meta, args.out_col, texts)
        print("[INFO] Khong co cau nao can convert. Da luu file.")
        return

    n_gpus, per_gpu_gib = detect_gpu_info()
    if n_gpus == 0:
        sys.exit("Khong phat hien GPU CUDA nao.")

    tp = choose_tp(args.tensor_parallel_size, n_gpus)
    cfg = read_config(args.model)
    quant, load_format, reason = choose_quantization(
        args.quant, args.model, cfg, tp, per_gpu_gib, args.gpu_memory_utilization
    )

    print(
        f"[INFO] GPU: {n_gpus}x ({per_gpu_gib:.1f} GB/GPU) | TP={tp} | "
        f"Quant={quant or 'BF16/pre-quant'} ({reason})"
    )

    llm = build_llm(args, cfg, tp, quant, load_format)
    mapping = run_itn(llm, unique_texts, system_prompt, args.batch_size, args.max_tokens)
    itn_texts = [mapping.get(t, t) for t in texts]

    save_output(output_path, ext, meta, args.out_col, itn_texts)
    print(f"[DONE] Da luu ket qua ITN ({len(itn_texts)} dong) -> {output_path}")


if __name__ == "__main__":
    main()
