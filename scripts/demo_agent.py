"""REPLAY demo of the ViEGA agent (probe before thinking + token cap + Gemini), for the defense. No GPU: uses the stored pre-thinking
states and the recorded E11 traces/answers, so every decision shown is exactly what the agent would have done on that item.
python scripts/demo_agent.py                 # 4 illustrative fresh items (caught runaway, false alarm, normal, missed)
python scripts/demo_agent.py --sid <id>      # one item; --image saves the question page to results/thesis/demo/<id>.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_cost as ac  # noqa: E402
from src.thesis import data, paths  # noqa: E402

X, K = 6000, 0.10


def show(it, score, thr, rank, n, save_image):
    print("=" * 78)
    print(f"Câu: {it['sid']}  (môn {it['subject']})")
    if save_image:
        d = paths.RESULTS_DIR / "demo"; d.mkdir(parents=True, exist_ok=True)
        img = data.load_items([it["sid"]])[it["sid"]].page_image
        (d / f"{Path(it['sid']).stem}.png").write_bytes(img); print(f"  ảnh đề: {d / (Path(it['sid']).stem + '.png')}")
    print(f"1) Đọc đề (chưa nghĩ token nào) → bộ dò: điểm rủi ro không hội tụ = {score:.2f} (xếp hạng {rank}/{n}; ngưỡng 10% = {thr:.2f})")
    if score >= thr:
        print("2) Quyết định: CHUYỂN NGAY sang Gemini (không nghĩ). Token nghĩ đã dùng: 0")
        print(f"   Gemini trả lời: {'ĐÚNG' if it['gem'] else 'SAI'}")
        print(f"   [Nếu đã để Qwen nghĩ: {it['tokens']:.0f} token, {'đúng' if not it['wrong'] else 'sai'}"
              f"{', không hội tụ' if it['loop'] else ''}]")
    elif it["tokens"] > X:
        print(f"2) Quyết định: để Qwen nghĩ, hạn {X} token → chưa xong ở {X} token → dừng, chuyển Gemini")
        print(f"   Token nghĩ đã dùng: {X}; Gemini trả lời: {'ĐÚNG' if it['gem'] else 'SAI'}"
              f"{'  (bộ dò bỏ sót: câu này không hội tụ)' if it['loop'] else ''}")
    else:
        print(f"2) Quyết định: để Qwen nghĩ (hạn {X}) → xong sau {it['tokens']:.0f} token")
        print(f"   Qwen trả lời: {'ĐÚNG' if not it['wrong'] else 'SAI'}")


def main() -> None:
    a = argparse.ArgumentParser(); a.add_argument("--sid"); a.add_argument("--image", action="store_true"); args = a.parse_args()
    M, V, pr_loop = ac.load()
    T = M + V; s = pr_loop(T); n = len(T)
    order = np.argsort(-s, kind="stable"); rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
    thr = s[order[int(round(K * n)) - 1]]
    if args.sid:
        picks = [i for i, it in enumerate(T) if it["sid"] == args.sid]
    else:
        caught = [i for i in order if T[i]["loop"]][:1]
        alarm = [i for i in order[:int(round(K * n))] if not T[i]["loop"]][:1]
        normal = [i for i in order[::-1] if not T[i]["wrong"] and T[i]["tokens"] < 3000][:1]
        missed = [i for i in order[::-1] if T[i]["loop"]][:1]
        picks = caught + alarm + normal + missed
    for i in picks:
        show(T[i], s[i], thr, rank[i], n, args.image)
    print("=" * 78)
    print("Phát lại từ trạng thái và lời giải đã lưu (E11, docs/fresh_prereg.md); không chạy mô hình trực tiếp.")


if __name__ == "__main__":
    main()
