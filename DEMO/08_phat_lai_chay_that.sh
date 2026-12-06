#!/usr/bin/env bash
# Bước 8. Phát lại từng bước tác tử Kế hoạch đã làm trong hai lần chạy thật, vài giây.
#
# Khi chạy thật, mô hình giải Qwen3-VL-8B-Thinking chạy trên GPU thuê, Gemini được gọi qua API, và mọi bước của tác tử
# được ghi kèm thời điểm vào results/thesis/agent_live*/episodes.jsonl. Script này chỉ ĐỌC nhật ký đó và in lại:
#   [thời điểm] Tự đánh giá: hai con số rủi ro đọc từ trạng thái ẩn trước khi nghĩ
#   [thời điểm] Lập kế hoạch: lợi ích kỳ vọng của các hành động tốt nhất, hành động được chọn, tự dự báo
#   [thời điểm] Suy nghĩ: số token, có xong trước ngân sách không
#   [thời điểm] Tự kiểm: xác suất đúng sau khi giải, giữ hay chuyển lên
#   Kết quả: câu trả lời cuối đến từ đâu, đúng hay sai theo đáp án chuẩn
# Bước 7 đã cho thấy tác tử chạy lại trên CPU chọn đúng các ngân sách này.
#
#   bash DEMO/08_phat_lai_chay_that.sh                 # 4 câu điển hình của lần chạy thứ hai
#   bash DEMO/08_phat_lai_chay_that.sh 1               # lần chạy thứ nhất
#   bash DEMO/08_phat_lai_chay_that.sh 2 <mã câu>      # một câu cụ thể
set -euo pipefail
cd "$(dirname "$0")/.."
LAN="${1:-2}"
if [ "$LAN" = "1" ]; then DIR=results/thesis/agent_live; else DIR=results/thesis/agent_live2; fi
echo "Đọc nhật ký: $DIR/episodes.jsonl ($(wc -l < "$DIR/episodes.jsonl") câu)"
if [ $# -ge 2 ]; then
  python scripts/demo_agent_live.py --dir "$DIR" --sid "$2"
else
  python scripts/demo_agent_live.py --dir "$DIR"
fi
