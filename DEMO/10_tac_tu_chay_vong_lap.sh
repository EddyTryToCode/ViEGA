#!/usr/bin/env bash
# Bước 10. Chạy MÃ THẬT của tác tử Kế hoạch trọn vòng lặp trên CPU, với một máy chủ mô hình giả. Khoảng 30 giây, cần
# dữ liệu VMMU, tải bằng DEMO/tai_du_lieu_vmmu.sh.
#
# Vì sao cần máy chủ giả: mô hình giải chạy trong llama-server trên GPU. Tác tử chỉ nói chuyện với máy chủ đó qua HTTP,
# giống hệt khi chạy thật. scripts/mock_llama_server.py là một máy chủ giả nói cùng giao thức: nó nhận ảnh đề, nhận ra
# câu nào, rồi phát lại TỪNG TOKEN lời giải đã lưu của Qwen cho câu đó, và DỪNG ĐÚNG ở max_tokens như llama-server.
# Nhờ vậy toàn bộ mã của tác tử chạy thật: đọc tự đánh giá, lập kế hoạch, gửi yêu cầu nghĩ với ngân sách đã chọn, nhận
# luồng token, cắt khi hết ngân sách, tự kiểm, và gọi công cụ Gemini.
#
# Những gì được thay bằng dữ liệu đã lưu, và vì sao:
#   - lời giải của Qwen: phát lại từ results/thesis/runs/E11/thinking/SC1/predictions.jsonl;
#   - hai con số tự đánh giá: lấy từ nhật ký lần chạy thật thứ hai, vì đọc trạng thái ẩn cần mô hình thật;
#   - câu trả lời của Gemini: lấy từ tệp đã lưu, không gọi API, không cần khóa.
# Kết quả vì vậy khác lần chạy thật ở phần lời giải: lần chạy thật lấy mẫu lời giải mới, còn ở đây là lời giải cũ.
# Ngân sách tác tử chọn thì trùng lần chạy thật, vì cùng tác tử và cùng hai con số tự đánh giá.
#
#   bash DEMO/10_tac_tu_chay_vong_lap.sh        # 6 câu VMMU
#   bash DEMO/10_tac_tu_chay_vong_lap.sh 20     # 20 câu
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:-6}"
PORT=8097
OUT=DEMO/ket_qua/vong_lap_tac_tu
if ! ls data/data/full_vqa-*.parquet >/dev/null 2>&1; then
  echo "Bước này cần ảnh đề VMMU. Chạy trước: bash DEMO/tai_du_lieu_vmmu.sh"; exit 1
fi
rm -f "$OUT"/episodes.jsonl "$OUT"/qwen_records.jsonl "$OUT"/percepts.jsonl "$OUT"/queue.tsv "$OUT"/ids.txt "$OUT"/gemini.json
mkdir -p "$OUT"

# 1. Chuẩn bị: hàng đợi N câu VMMU có trong cả lời giải đã lưu và nhật ký chạy thật, tệp tự đánh giá, tệp Gemini.
python - "$N" "$OUT" <<'PY'
import json, sys
sys.path.insert(0, "DEMO")
from _chung import dap_an, tra_loi_gemini
n, out = int(sys.argv[1]), sys.argv[2]
e11 = {json.loads(l)["sample_id"] for l in open("results/thesis/runs/E11/thinking/SC1/predictions.jsonl")}
per = [json.loads(l) for l in open("results/thesis/agent_live2/percepts.jsonl")]
G = tra_loi_gemini()
chon = [p for p in per if p["sid"].endswith(".png") and p["sid"] in e11 and p["sid"] in G][:n]
open(f"{out}/queue.tsv", "w").write("".join(p["sid"] + "\n" for p in chon))
open(f"{out}/ids.txt", "w").write("".join(p["sid"] + "\n" for p in chon))
with open(f"{out}/percepts.jsonl", "w") as f:
    for p in chon:
        f.write(json.dumps({"sid": p["sid"], "r_loop": p["r_loop"], "r_wrong": p["r_wrong"], "ms": p["ms"]}) + "\n")
json.dump({p["sid"]: {"answer": dap_an(G[p["sid"]]) or None, "latency_s": (G[p["sid"]].get("latency_ms") or 0) / 1000}
           for p in chon}, open(f"{out}/gemini.json", "w"))
print(f"Hàng đợi {len(chon)} câu VMMU.")
PY

# 2. Bật máy chủ giả ở cổng $PORT, tắt nó khi script kết thúc dù thành công hay lỗi.
python scripts/mock_llama_server.py $PORT E11/thinking/SC1 "$OUT/ids.txt" &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
echo "Máy chủ giả đã sẵn sàng."

# 3. Chạy tác tử thật: hai tác tử chéo theo nửa dữ liệu như lần chạy thật thứ hai, một luồng xử lý.
python scripts/run_agent_live.py --queue "$OUT/queue.tsv" --agent-dir results/thesis/viega/agent_native --cross-fit \
  --sense file --gemini "$OUT/gemini.json" --urls http://127.0.0.1:$PORT --parallel 1 --mock --out "$OUT" --deadline-h 0.5 --margin-min 0

# 4. In lại từng bước của từng câu bằng cùng công cụ phát lại của bước 8, rồi so ngân sách với lần chạy thật.
python scripts/demo_agent_live.py --dir "$OUT" 2>/dev/null | grep -v "Nhật ký thật" | head -60 || true
echo "Các dòng trên là của máy chủ giả, nên thời gian suy nghĩ gần 0 giây."
python - "$OUT" <<'PY'
import json, sys
that = {json.loads(l)["sid"]: json.loads(l) for l in open("results/thesis/agent_live2/episodes.jsonl")}
moi = [json.loads(l) for l in open(f"{sys.argv[1]}/episodes.jsonl")]
loi = [e for e in moi if "error" in e]
khop = sum(e.get("budget") == that[e["sid"]]["budget"] for e in moi if "error" not in e)
print(f"\n{len(moi)} câu đã chạy, {len(loi)} lỗi. Ngân sách trùng lần chạy thật thứ hai: {khop}/{len(moi) - len(loi)} câu.")
for e in loi:
    print("  lỗi:", e["sid"], e["error"][:200])
PY
