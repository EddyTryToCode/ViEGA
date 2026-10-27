# Tác tử kết hợp được và mất ở đâu — mô tả (khám phá) trên E11

Kết hợp(6000): 10% câu có điểm bộ dò không hội tụ cao nhất → Gemini trước khi nghĩ; còn lại nghĩ tối đa 6000 token. Không hội tụ = chạm ngân sách 12.000 token.

## MMMU-Pro mới (930 câu, 112 không hội tụ)

| | Số câu | Ghi chú |
|---|---|---|
| Chuyển trước khi nghĩ | 93 | trong đó 55 câu thật sự không hội tụ (tỉ lệ chọn đúng 59%) |
| Không hội tụ bị bỏ sót | 57 | vẫn bị hạn 6000 token cắt → Gemini, nhưng đã tốn 6000 token mỗi câu |
| Báo nhầm (chuyển nhưng lẽ ra kết thúc được) | 38 | Qwen tự làm đúng 23 câu; Gemini đúng 31 câu |
| Câu được chuyển: Qwen đúng → Gemini sai (mất) | 4 | |
| Câu được chuyển: Qwen sai → Gemini đúng (được) | 37 | |
| Token không phải nghĩ nhờ chuyển trước (so với hạn 6000) | 508985 | 14.6% tổng token khi nghĩ hết |

Môn có nhiều câu được chuyển trước khi nghĩ nhất:

| Môn | Được chuyển | Không hội tụ thật | Tổng câu |
|---|---|---|---|
| Mechanical_Engineering | 19 | 14 | 36 |
| Architecture_and_Engineering | 16 | 21 | 35 |
| Electronics | 14 | 16 | 25 |
| Music | 8 | 8 | 34 |
| Materials | 6 | 12 | 34 |
| Energy_and_Power | 6 | 11 | 24 |

Ví dụ bỏ sót (điểm bộ dò thấp nhất trong các câu không hội tụ):

- `MMMUPro_test_Marketing_40` (Marketing): điểm 0.09, 12005 token
- `MMMUPro_test_Computer_Science_70` (Computer_Science): điểm 0.09, 12005 token
- `MMMUPro_test_Art_231` (Art): điểm 0.12, 12005 token

## VMMU Kiểm tra (196 câu, 38 không hội tụ)

| | Số câu | Ghi chú |
|---|---|---|
| Chuyển trước khi nghĩ | 20 | trong đó 16 câu thật sự không hội tụ (tỉ lệ chọn đúng 80%) |
| Không hội tụ bị bỏ sót | 22 | vẫn bị hạn 6000 token cắt → Gemini, nhưng đã tốn 6000 token mỗi câu |
| Báo nhầm (chuyển nhưng lẽ ra kết thúc được) | 4 | Qwen tự làm đúng 2 câu; Gemini đúng 3 câu |
| Câu được chuyển: Qwen đúng → Gemini sai (mất) | 0 | |
| Câu được chuyển: Qwen sai → Gemini đúng (được) | 13 | |
| Token không phải nghĩ nhờ chuyển trước (so với hạn 6000) | 118186 | 12.9% tổng token khi nghĩ hết |

Môn có nhiều câu được chuyển trước khi nghĩ nhất:

| Môn | Được chuyển | Không hội tụ thật | Tổng câu |
|---|---|---|---|
| Physics | 8 | 12 | 28 |
| Biology | 7 | 11 | 26 |
| Chemistry | 3 | 4 | 21 |
| IQTest | 2 | 4 | 21 |

Ví dụ bỏ sót (điểm bộ dò thấp nhất trong các câu không hội tụ):

- `Math_0319_test_063_question_17_page_2_key_C_vqa.png` (Math): điểm 0.11, 12511 token
- `Biology_0281_test_071_question_36_page_5_key_C_vqa.png` (Biology): điểm 0.37, 12005 token
- `Geography_0071_test_006_question_14_page_3_key_A_vqa.png` (Geography): điểm 0.38, 12005 token

