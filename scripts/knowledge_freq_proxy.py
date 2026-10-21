"""Đếm tần suất cụm từ trong kho dữ liệu mở Dolma v1.7 qua API infini-gram (Liu et al., COLM 2024).

Dùng làm phép đo gián tiếp cho lập luận "kiến thức hiếm" (Kandpal et al., ICML 2023):
dữ liệu huấn luyện của Qwen3-VL không được công bố nên không đo trực tiếp được.
Chạy: python scripts/knowledge_freq_proxy.py  ->  results/thesis/tables/knowledge_frequency_proxy.md
"""
import datetime, json, time, urllib.request

INDEX = "v4_dolma-v1_7_llama"
# (cụm tiếng Việt, cụm tiếng Anh tương ứng, nhóm)
PAIRS = [
    ("biển báo", "traffic sign", "kiến thức mô hình hay sai"),
    ("luật giao thông", "traffic law", "kiến thức mô hình hay sai"),
    ("nhường đường", "yield to", "kiến thức mô hình hay sai"),
    ("vạch kẻ đường", "road marking", "kiến thức mô hình hay sai"),
    ("biểu đồ miền", "area chart", "kiến thức mô hình hay sai"),
    ("cơ cấu kinh tế", "economic structure", "kiến thức mô hình hay sai"),
    ("quang hợp", "photosynthesis", "đối chiếu: kiến thức phổ thông"),
    ("bước sóng", "wavelength", "đối chiếu: kiến thức phổ thông"),
]

def count(q):
    req = urllib.request.Request("https://api.infini-gram.io/", method="POST",
        data=json.dumps({"index": INDEX, "query_type": "count", "query": q}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["count"]

rows = []
for vi, en, grp in PAIRS:
    rows.append((vi, count(vi), en, count(en), grp)); time.sleep(1)
out = ["# Tần suất cụm từ trong Dolma v1.7 (infini-gram, index `%s`)" % INDEX,
       "", "Ngày chạy: %s. Số lần xuất hiện chính xác của chuỗi token." % datetime.date.today(), "",
       "| Tiếng Việt | Số lần | Tiếng Anh | Số lần | Nhóm |", "|---|---|---|---|---|"]
out += ["| %s | %d | %s | %d | %s |" % r for r in rows]
open("results/thesis/tables/knowledge_frequency_proxy.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
