"""Show what the ViEGA-Kế hoạch agent actually did in the LIVE run (docs/agent_live_prereg.md): the logged steps of chosen
episodes, with timestamps, the expected utility of every action, the agent's own forecast and the outcome.
python scripts/demo_agent_live.py                  # 4 typical episodes: asked Gemini at once, cut at its budget, kept, long think
python scripts/demo_agent_live.py --sid <id>       # one episode; --dir to read another run (default results/thesis/agent_live)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402


def show(e, q, gem_ok):
    print("=" * 78)
    print(f"Câu: {e['sid']}")
    for s in e["steps"]:
        k = s["kind"]
        if k == "tự đánh giá trước khi nghĩ":
            print(f"[{s['t']:7.1f} s] Tự đánh giá: rủi ro không hội tụ {s['r_loop']:.2f}, rủi ro sai {s['r_wrong']:.2f} (đọc đề {s['sensor_ms'] / 1000:.1f} s trên GPU 1)")
        elif k == "lập kế hoạch":
            eu = e["plan"]["eu"]; best = sorted(eu.items(), key=lambda kv: -kv[1])[:3]
            f = s["forecast"]
            print(f"[{s['t']:7.1f} s] Lập kế hoạch: {s['diagnosis']}; lợi ích kỳ vọng tốt nhất: "
                  + ", ".join(("hỏi Gemini ngay" if b == "0" else f"nghĩ ≤{int(b):,}".replace(",", ".")) + f" = {v:.0f}" for b, v in best))
            print(f"            → chọn {'HỎI GEMINI NGAY' if s['budget'] == 0 else 'nghĩ tối đa ' + format(s['budget'], ',').replace(',', '.') + ' token'}; "
                  f"tự dự báo: đúng {f['acc']:.0%}, {f['tokens']:.0f} token, gọi ngoài {f['call']:.0%}")
        elif k == "suy nghĩ":
            print(f"[{s['t']:7.1f} s] Suy nghĩ: {s['tokens']} token trong {s['seconds']:.0f} s, "
                  + (f"xong, đáp án {s['answer']}" if s["finished"] else f"chưa xong ở {s['max_tokens']} token → dừng"))
        elif k == "tự kiểm sau khi trả lời":
            print(f"[{s['t']:7.1f} s] Tự kiểm: P(đúng) ước lượng {s['p_correct']:.2f} → {'giữ' if s['keep'] else 'chuyển Gemini'}")
        elif k == "gọi công cụ Gemini":
            print(f"[{s['t']:7.1f} s] Gọi công cụ Gemini: đáp án {s['answer']} (độ trễ đã ghi {s['seconds']:.1f} s)")
    ok = gem_ok if e["called"] else q.get("is_correct")
    print(f"Kết quả: {e['source']} trả lời {e['answer']} → {'ĐÚNG' if ok else 'SAI'} (đáp án chuẩn {q.get('ground_truth', '?')}); "
          f"{e['tokens']} token suy nghĩ; tổng {e['seconds']:.0f} s")


def main() -> None:
    a = argparse.ArgumentParser(); a.add_argument("--sid"); a.add_argument("--dir", default=str(paths.RESULTS_DIR / "agent_live")); args = a.parse_args()
    d = Path(args.dir)
    eps = [json.loads(l) for l in open(d / "episodes.jsonl", encoding="utf-8") if l.strip() and "error" not in l]
    Q = {json.loads(l)["sample_id"]: json.loads(l) for l in open(d / "qwen_records.jsonl", encoding="utf-8") if l.strip()}
    gm = {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl", encoding="utf-8")}
    gv = {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.RESULTS_DIR.parent / "frontier/gemini-3.8-flash/predictions.jsonl", encoding="utf-8")}
    g = lambda s: (gm.get(s) or gv.get(s) or {})
    if args.sid:
        picks = [e for e in eps if e["sid"] == args.sid]
    else:
        pre = [e for e in eps if e["budget"] == 0][:1]
        cut = [e for e in eps if e["budget"] > 0 and e["called"]][:1]
        kept = [e for e in eps if e["source"] == "qwen" and e["tokens"] < 2000][:1]
        long = sorted([e for e in eps if e["source"] == "qwen"], key=lambda e: -e["tokens"])[:1]
        picks = pre + cut + kept + long
    for e in picks:
        q = Q.get(e["sid"], {"ground_truth": g(e["sid"]).get("ground_truth")})
        show(e, q, bool(g(e["sid"]).get("is_correct")))
    print("=" * 78)
    print("Nhật ký thật của lần chạy trực tiếp trên Kaggle T4 x2 (docs/agent_live_prereg.md).")


if __name__ == "__main__":
    main()
