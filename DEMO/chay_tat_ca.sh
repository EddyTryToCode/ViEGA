#!/usr/bin/env bash
# Chạy lần lượt mọi bước demo trên CPU, dừng ngay khi một bước lỗi. Khoảng 3 phút.
#
#   bash DEMO/chay_tat_ca.sh            # đủ các bước
#   bash DEMO/chay_tat_ca.sh --nhanh    # bỏ bảng chạy lâu nhất ở bước 3 và bỏ bước 13, khoảng 1 phút
#
# Bước 9 và 10 cần ảnh đề VMMU. Nếu chưa tải dữ liệu bằng DEMO/tai_du_lieu_vmmu.sh, hai bước này được bỏ qua và
# script in lý do. Bước 13 cần bộ đệm trạng thái ẩn 168 MB không có trên git; nếu thiếu, bước đó tự in lý do và bỏ qua.
# Không bước nào gọi mô hình, gọi Gemini hay ghi đè tệp kết quả trong results/.
# Toàn bộ đầu ra cũng được lưu vào DEMO/ket_qua/nhat_ky_chay_tat_ca.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p DEMO/ket_qua
exec > >(tee DEMO/ket_qua/nhat_ky_chay_tat_ca.txt) 2>&1
NHANH="${1:-}"

buoc() {   # buoc <tên> <lệnh...>: in tiêu đề, đo thời gian, dừng nếu lỗi
  local ten="$1"; shift
  printf '\n\n########## %s ##########\n' "$ten"
  local t0=$SECONDS
  "$@"
  printf -- '---------- xong sau %s giây ----------\n' "$((SECONDS - t0))"
}

buoc "0. Kiểm tra môi trường"            python DEMO/00_kiem_tra_moi_truong.py
buoc "1. Kiểm thử mã nguồn"              bash DEMO/01_kiem_thu.sh
buoc "2. Tính lại 25 con số"             python DEMO/02_tinh_lai_so_lieu.py
buoc "3. Dựng lại bảng kết quả"          python DEMO/03_dung_lai_bang.py $NHANH
buoc "4. Một câu từ đầu đến cuối"        python DEMO/04_mot_cau_tu_dau_den_cuoi.py
buoc "5. Chuyển câu lên Gemini"          python DEMO/05_chuyen_len_gemini.py
buoc "6. Từ chối có bảo đảm"             python DEMO/06_tu_choi_bao_dam.py
buoc "7. Tác tử lập kế hoạch"            python DEMO/07_lap_ke_hoach_ngan_sach.py --phat-lai
buoc "8. Phát lại lần chạy thật"         bash DEMO/08_phat_lai_chay_that.sh
if ls data/data/full_vqa-*.parquet >/dev/null 2>&1; then
  buoc "9. Xem ảnh đề"                   python DEMO/09_xem_cau_hoi.py
  buoc "10. Tác tử chạy trọn vòng lặp"   bash DEMO/10_tac_tu_chay_vong_lap.sh
else
  printf '\n\nBỏ qua bước 9 và 10 vì chưa có ảnh đề VMMU. Tải bằng: bash DEMO/tai_du_lieu_vmmu.sh\n'
fi
buoc "11. Chẩn đoán lỗi"                 python DEMO/11_chan_doan_loi.py
buoc "12. Kiến trúc tác tử"              python DEMO/12_kien_truc_tac_tu.py
if [ "$NHANH" != "--nhanh" ]; then
  buoc "13. Học lại bộ dò và bộ gộp"     python DEMO/13_hoc_lai_bo_do.py
fi

# Kiểm tra cuối: demo không được thay đổi tệp nào đã đưa lên git trong results/.
if command -v git >/dev/null && git rev-parse --git-dir >/dev/null 2>&1; then
  if [ -z "$(git status --porcelain -- results)" ]; then
    printf '\nresults/ không bị thay đổi.\n'
  else
    printf '\nCẢNH BÁO: results/ có thay đổi:\n'; git status --porcelain -- results; exit 1
  fi
fi
printf '\nĐã chạy xong mọi bước. Nhật ký: DEMO/ket_qua/nhat_ky_chay_tat_ca.txt\n'
