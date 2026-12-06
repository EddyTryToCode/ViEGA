#!/usr/bin/env bash
# Bước 1. Chạy bộ kiểm thử của mã nguồn, khoảng 2 giây.
#
# tests/thesis/test_thesis_pipeline.py có 24 kiểm thử, không gọi mạng và không cần GPU. Chúng kiểm:
#   - câu lệnh gửi cho mô hình giống từng byte câu lệnh gốc của VMMU, và không lộ mã câu, vì mã câu chứa đáp án;
#   - bộ đọc đáp án dạng {A}, cách cắt ảnh, các phép thống kê như bootstrap và McNemar;
#   - quy tắc chuyển câu lên và đường chạy đầy đủ của pipeline với một mô hình giả.
# 5 kiểm thử cần ảnh đề VMMU trong data/data/. Nếu chưa tải dữ liệu, chúng được BỎ QUA chứ không báo lỗi:
#   kết quả mong đợi trên bản clone sạch là "19 passed, 5 skipped"; sau khi tải dữ liệu là "24 passed".
set -euo pipefail
cd "$(dirname "$0")/.."          # chạy từ gốc kho để pytest tìm được gói src/
python -m pytest tests -q -rs
