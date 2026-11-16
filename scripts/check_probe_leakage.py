"""Leakage audit for every probe train/test split used in the thesis (29/10/2026).

Checks, for each (training set, evaluation set) pair actually used:
  1. sample_id overlap;
  2. exact duplicate page images (md5 of the image bytes);
  3. near-duplicate page images: candidates by 16x16 average hash (Hamming <= 8 bits), CONFIRMED only if the 128x128 grayscale
     pixel correlation is >= 0.97 (the hash alone flags many different pages with similar layout; checked by eye 29/10).
A question key parsed from the VMMU id (subject, test, question number) was tried and dropped: the same number in the same test id
can be a different question on another page (checked by eye), so it is not a duplicate signal.
Writes the confirmed duplicates to results/thesis/tables/viega/probe_leakage_dups.json for sensitivity re-scoring.
python scripts/check_probe_leakage.py -> results/thesis/tables/viega/probe_leakage.md
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

V = paths.RESULTS_DIR / "viega"
OUT = paths.TABLES_DIR / "viega" / "probe_leakage.md"


def ids_file(name):
    return [l.strip() for l in open(V / "logprob_pilot" / name) if l.strip()]


def run_ids(run):
    return [json.loads(l)["sample_id"] for l in open(paths.RUNS_DIR / run / "predictions.jsonl") if l.strip()]


def state_ids(sub):
    return [p.name[:-4] for p in (V / "probe" / sub).glob("*.npz")]


def ahash(b):
    im = Image.open(io.BytesIO(b)).convert("L").resize((16, 16))
    a = np.asarray(im, dtype=np.float32)
    return (a > a.mean()).flatten()


def small(b):
    a = np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((128, 128)), dtype=np.float32).flatten()
    return (a - a.mean()) / (a.std() + 1e-6)


def main():
    pilot, held = ids_file("mmmu_pilot_ids.txt"), ids_file("mmmu_heldout_ids.txt")
    H, X, T = run_ids("E1/thinking/C0"), run_ids("E5/thinking/C0"), run_ids("E3/thinking/C0")
    F = state_ids("states_ckpt/E1F__thinking__C0")  # the 91 E1F items actually in the 1,251-item training set
    train_1160 = set(pilot) | set(H) | set(X)
    train_1251 = train_1160 | set(F)
    vmmu_unused = state_ids("states_vmmu_pre/BASE__thinking__C0")
    e11 = run_ids("E11/thinking/SC1")
    e7 = run_ids("E7/thinking/EN")
    e9 = sorted({s for k in ("SC1", "SC2", "SC3", "SC4") for s in run_ids(f"E9/thinking/{k}")})
    e8 = run_ids("E8/thinking4b/C0")
    pairs = [
        ("Bộ dò 09/10 (1.160)", train_1160, "MMMU-Pro giữ riêng (1.330)", held),
        ("Bộ dò 09/10 (1.160)", train_1160, "VMMU kiểm tra (T, 200)", T),
        ("Bộ dò 09/10 (1.160)", train_1160, "VMMU chưa dùng (1.497)", vmmu_unused),
        ("Bộ dò 1.251 (không hội tụ, tác tử)", train_1251, "Lời dặn tiếng Anh (E7, 610)", e7),
        ("Bộ dò 1.251 (không hội tụ, tác tử)", train_1251, "Lấy mẫu (E9)", e9),
        ("Bộ dò 1.251 (không hội tụ, tác tử)", train_1251, "Câu mới / chạy thật (E11, 1.126)", e11),
        ("Bộ dò 1.251 (không hội tụ, tác tử)", train_1251, "MMMU-Pro giữ riêng (1.330)", held),
        ("Bộ dò 4B (400 phần thử)", set(pilot) & set(e8), "4B giữ riêng (400)", [s for s in e8 if s not in set(pilot)]),
    ]
    every = set().union(*[set(a) | set(b) for _, a, _, b in pairs])
    items = data.load_items(sorted(every), with_images=True)
    md5 = {s: hashlib.md5(it.page_image).hexdigest() for s, it in items.items() if it.page_image}
    ah = {s: ahash(it.page_image) for s, it in items.items() if it.page_image}
    sm = {s: small(it.page_image) for s, it in items.items() if it.page_image}
    L = ["# Kiểm tra rò rỉ dữ liệu của bộ dò (29/10/2026)", "",
         f"Ảnh đọc được: {len(md5)}/{len(every)} câu. Gần trùng = mã băm trung bình 16×16 lệch ≤ 4/256 bit.", "",
         "| Tập học | Tập chấm | Số câu chấm | Trùng ID | Trùng ảnh (md5) | Gần trùng ảnh (đã xác nhận) | Ứng viên mã băm bị loại |",
         "|---|---|---|---|---|---|---|"]
    dups = {}
    details = []
    for na, A, nb, B in pairs:
        A, B = set(A), set(B)
        id_ov = A & B
        hA = {}
        for s in A:
            if s in md5:
                hA.setdefault(md5[s], []).append(s)
        md5_ov = [(s, hA[md5[s]]) for s in B - A if s in md5 and md5[s] in hA]
        Al = [s for s in A if s in ah]
        MA = np.stack([ah[s] for s in Al]) if Al else np.zeros((0, 256), bool)
        near, rejected = [], 0
        for s in B - A:
            if s in ah and len(MA):
                d = (MA != ah[s]).sum(1)
                for j in np.where(d <= 8)[0]:
                    r = float(np.mean(sm[s] * sm[Al[j]]))
                    if r >= 0.97:
                        near.append((s, Al[j], round(r, 3)))
                        break
                else:
                    rejected += int((d <= 8).any())
        q_ov = []
        dups[f"{na} -> {nb}"] = sorted({s for s, _ in md5_ov} | {s for s, _, _ in near})
        L.append(f"| {na} | {nb} | {len(B)} | {len(id_ov)} | {len(md5_ov)} | {len(near)} | {rejected} |")
        if id_ov or md5_ov or near:
            details.append(f"### {na} → {nb}")
            details += [f"- trùng ID: {s}" for s in sorted(id_ov)[:20]] + ([f"- … ({len(id_ov)} câu)"] if len(id_ov) > 20 else [])
            details += [f"- trùng ảnh: {s} = {o}" for s, o in md5_ov[:20]]
            details += [f"- gần trùng (tương quan {r}): {s} ~ {o}" for s, o, r in near[:30]]
            details.append("")
    L += ["", "## Chi tiết", ""] + (details or ["Không có trùng lặp nào."])
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT.parent / "probe_leakage_dups.json").write_text(json.dumps(dups, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
