"""EXPLORATORY (descriptive, frozen E11 data of docs/fresh_prereg.md): where does the hybrid agent (probe top 10% before thinking + 6,000-token cap)
gain and lose? Caught vs missed runaways, false alarms, by subject, examples. Output: results/thesis/tables/viega/hybrid_errors.md
python scripts/analyze_hybrid_errors.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_cost as ac  # noqa: E402
from src.thesis import paths  # noqa: E402

X, K = 6000, 0.10


def main() -> None:
    M, V, pr_loop = ac.load()
    L = ["# Tác tử kết hợp được và mất ở đâu — mô tả (khám phá) trên E11", "",
         f"Kết hợp({X}): {K:.0%} câu có điểm bộ dò không hội tụ cao nhất → Gemini trước khi nghĩ; còn lại nghĩ tối đa {X} token. "
         "Không hội tụ = chạm ngân sách 12.000 token.", ""]
    for name, T in (("MMMU-Pro mới", M), ("VMMU Kiểm tra", V)):
        s = pr_loop(T); n = len(T); k = int(round(K * n))
        pre = np.zeros(n, bool); pre[np.argsort(-s, kind="stable")[:k]] = True
        tok = np.array([it["tokens"] for it in T]); loop = tok >= 11900
        q = np.array([not it["wrong"] for it in T]); g = np.array([bool(it["gem"]) for it in T])
        saved = np.where(pre, np.minimum(tok, X), 0).sum()  # tokens a matched cap would still have burnt on these items (approx.: cap X)
        L += [f"## {name} ({n} câu, {int(loop.sum())} không hội tụ)", "",
              "| | Số câu | Ghi chú |", "|---|---|---|",
              f"| Chuyển trước khi nghĩ | {k} | trong đó {int((pre & loop).sum())} câu thật sự không hội tụ (tỉ lệ chọn đúng {(pre & loop).sum() / k:.0%}) |",
              f"| Không hội tụ bị bỏ sót | {int((~pre & loop).sum())} | vẫn bị hạn {X} token cắt → Gemini, nhưng đã tốn {X} token mỗi câu |",
              f"| Báo nhầm (chuyển nhưng lẽ ra kết thúc được) | {int((pre & ~loop).sum())} | Qwen tự làm đúng {int((pre & ~loop & q).sum())} câu; Gemini đúng {int((pre & ~loop & g).sum())} câu |",
              f"| Câu được chuyển: Qwen đúng → Gemini sai (mất) | {int((pre & q & ~g).sum())} | |",
              f"| Câu được chuyển: Qwen sai → Gemini đúng (được) | {int((pre & ~q & g).sum())} | |",
              f"| Token không phải nghĩ nhờ chuyển trước (so với hạn {X}) | {saved:.0f} | {saved / tok.sum():.1%} tổng token khi nghĩ hết |", ""]
        sub = Counter(it["subject"] for it, p in zip(T, pre) if p); allsub = Counter(it["subject"] for it in T)
        lp = Counter(it["subject"] for it, l in zip(T, loop) if l)
        top = sorted(sub, key=lambda x: -sub[x])[:6]
        L += ["Môn có nhiều câu được chuyển trước khi nghĩ nhất:", "", "| Môn | Được chuyển | Không hội tụ thật | Tổng câu |", "|---|---|---|---|"]
        L += [f"| {m} | {sub[m]} | {lp[m]} | {allsub[m]} |" for m in top]
        miss = [(it, sc) for it, sc, p, l in zip(T, s, pre, loop) if l and not p]
        miss.sort(key=lambda x: x[1])
        L += ["", "Ví dụ bỏ sót (điểm bộ dò thấp nhất trong các câu không hội tụ):", ""]
        L += [f"- `{it['sid']}` ({it['subject']}): điểm {sc:.2f}, {it['tokens']:.0f} token" for it, sc in miss[:3]]
        L.append("")
    out = paths.TABLES_DIR / "viega" / "hybrid_errors.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
