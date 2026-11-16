"""Wall-clock cost per item of the agent vs self-consistency, measured on the same hardware (Kaggle 2x T4) for the reserve set (Qwen3-VL-8B-Thinking):
generation = E17 traces (llama.cpp Q4_K_M, 2 slots), re-read = state extraction of the same traces (transformers fp16, results/thesis/kaggle_out/vmmu-r-states/run.log).
Also the Modal L4 throughput of the test traces for reference.  python scripts/cost_time_12_11.py -> results/thesis/tables/viega/cost_time_12_11.md
"""
import datetime as dt
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent


def span_h(recs):
    t = sorted(dt.datetime.fromisoformat(r["created_utc"]) for r in recs); return (t[-1] - t[0]).total_seconds() / 3600


def main():
    gen = [json.loads(l) for l in open(R / "results/thesis/runs/E17/thinking/SC1/predictions.jsonl")]
    log = [json.loads(l) for l in open(R / "results/thesis/kaggle_out/vmmu-r-states/run.log") if l.startswith("{") and '"tag": "reserve"' in l]
    read_min, read_n = log[-1]["elapsed_min"], log[-1]["done"]
    g_s = span_h(gen) * 3600 / len(gen); r_s = read_min * 60 / read_n
    test = []
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        test.append([json.loads(l) for l in open(R / p)])
    l4 = sum(span_h(t) for t in test) * 3600 / sum(len(t) for t in test)
    rows = [("Một lời giải (không tự đánh giá)", g_s, 1), ("Tác tử 1.0: một lời giải + một lượt đọc", g_s + r_s, None),
            ("Self-consistency, 2 lời giải", 2 * g_s, 2), ("Self-consistency, 3 lời giải", 3 * g_s, 3), ("Self-consistency, 5 lời giải", 5 * g_s, 5)]
    out = ["# Chi phí thời gian mỗi câu: tác tử so với self-consistency (12/11)", "",
           f"Cùng phần cứng Kaggle 2×T4, tập Dự trữ, Qwen3-VL-8B-Thinking: sinh {len(gen)} lời giải trong {span_h(gen):.2f} giờ (llama.cpp Q4_K_M, 2 khe song song) = {g_s:.1f} giây/câu; "
           f"đọc lại trạng thái {read_n} câu trong {read_min:.0f} phút (transformers fp16) = {r_s:.1f} giây/câu, tức {r_s / g_s:.0%} một lần giải.", "",
           "| Cách | Giây/câu (2×T4) | So với một lời giải |", "|---|---|---|"]
    for name, s, _ in rows:
        out.append(f"| {name} | {s:.0f} | ×{s / g_s:.2f} |")
    out += ["", f"Tham chiếu: lời giải phần Chấm trên Modal L4 (4 khe) = {l4:.1f} giây/câu cho mỗi GPU."]
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/cost_time_12_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
