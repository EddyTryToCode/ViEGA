"""EXPLORATORY (not pre-registered): is the "loop" label (completion_tokens >= 11,900) real repetition or just long reasoning?
Text statistics of the thinking traces, capped vs long-but-finished vs normal. Output: results/thesis/tables/viega/loop_text.md
python scripts/analyze_loop_text.py
"""
from __future__ import annotations

import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402

RUNS = [("E4/thinking/C0", "MMMU-Pro, tham lam"), ("E3/thinking/C0", "VMMU Kiểm tra, tham lam"), ("E11/thinking/SC1", "Câu mới, lấy mẫu")]
LOOP = 11900
WAIT = re.compile(r"\b(wait|hmm|let me (?:re-?check|check again|verify|double-check)|alternatively|chờ đã|khoan)\b", re.I)


def stats(text: str) -> dict:
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 20]
    seen, dup, tail_dup = set(), 0, 0
    cut = int(len(lines) * 0.75)
    for i, l in enumerate(lines):
        if l in seen:
            dup += 1; tail_dup += i >= cut
        seen.add(l)
    tail = text[int(len(text) * 0.75):].encode()
    n_tail = max(1, len(lines) - cut)
    return {"dup": dup / max(1, len(lines)), "tail_dup": tail_dup / n_tail,
            "zlib_tail": len(zlib.compress(tail)) / max(1, len(tail)),
            "wait_per_1k": 1000 * len(WAIT.findall(text)) / max(1, len(text))}


def main() -> None:
    L = ["# Nhãn lặp vòng có phải lặp thật? — phân tích khám phá (không đăng ký trước)", "",
         "Lặp vòng = chạm ngân sách (≥ 11.900 token). So sánh văn bản suy nghĩ của ba nhóm. Dòng lặp = dòng (≥ 20 ký tự) trùng nguyên văn "
         "một dòng trước đó; đuôi = 25% cuối lời giải; nén = kích thước zlib / kích thước gốc của đuôi (càng thấp càng lặp); "
         "tự nghi ngờ = số lần \"wait / hmm / let me re-check / alternatively…\" trên 1.000 ký tự.", "",
         "| Run | Nhóm | n | Dòng lặp (trung vị) | Dòng lặp ở đuôi (trung vị) | ≥ 30% dòng đuôi lặp | Nén đuôi | Tự nghi ngờ / 1k ký tự | Đúng |",
         "|---|---|---|---|---|---|---|---|---|"]
    for run, label in RUNS:
        recs = [json.loads(l) for l in open(paths.RUNS_DIR / run / "predictions.jsonl", encoding="utf-8")]
        groups = {"Lặp vòng (≥ 11.900)": [r for r in recs if (r["completion_tokens"] or 0) >= LOOP],
                  "Dài, kết thúc được (6.000–11.899)": [r for r in recs if 6000 <= (r["completion_tokens"] or 0) < LOOP],
                  "Bình thường (< 6.000)": [r for r in recs if (r["completion_tokens"] or 0) < 6000]}
        for g, rs in groups.items():
            if not rs:
                continue
            S = [stats(r.get("reasoning_content") or "") for r in rs]
            col = lambda k: np.array([s[k] for s in S])
            L.append(f"| {label} | {g} | {len(rs)} | {np.median(col('dup')):.1%} | {np.median(col('tail_dup')):.1%} | "
                     f"{(col('tail_dup') >= 0.3).mean():.0%} | {np.median(col('zlib_tail')):.3f} | {np.median(col('wait_per_1k')):.2f} | "
                     f"{np.mean([bool(r['is_correct']) for r in rs]):.3f} |")
    out = paths.TABLES_DIR / "viega" / "loop_text.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
