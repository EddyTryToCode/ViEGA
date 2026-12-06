#!/usr/bin/env bash
# Tải ảnh đề VMMU từ Hugging Face vào data/data/, khoảng 1,4 GB. Chỉ cần cho:
#   - bước 9, xem ảnh một câu hỏi;
#   - 5 kiểm thử dùng dữ liệu thật trong bước 1, nếu chưa tải chúng được bỏ qua.
# Các bước còn lại không cần tải gì.
# Bộ dữ liệu: https://huggingface.co/datasets/anvo25/vmmu, công khai, không cần đăng nhập.
# Chỉ tải các tệp full_vqa, là ảnh nguyên trang mà khóa luận dùng, và hai tệp cropped_random_subset_vqa*
# mà kiểm thử câu lệnh ở bước 1 cần.
set -euo pipefail
cd "$(dirname "$0")/.."
if ls data/data/full_vqa-*.parquet >/dev/null 2>&1; then
  echo "Đã có dữ liệu trong data/data/, không tải lại."; exit 0
fi
command -v hf >/dev/null || { echo "Cần lệnh hf: pip install -U huggingface_hub"; exit 1; }
hf download anvo25/vmmu --repo-type dataset --include "data/full_vqa-*.parquet" --include "data/cropped_random_subset_vqa*.parquet" --local-dir data
ls -la data/data
