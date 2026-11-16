"""Part B of docs/plan_30_10.md, written 29/10/2026 BEFORE any B1/B2/B3 state existed. Run once per part:
  python scripts/analyze_plan_b.py b1   # states_pool/  -> results/thesis/tables/viega/plan_b1_pool.md
  python scripts/analyze_plan_b.py b2   # states_blank/ -> results/thesis/tables/viega/plan_b2_blank.md
  python scripts/analyze_plan_b.py b3   # states_b3/    -> results/thesis/tables/viega/plan_b3_within.md

B1 (hypothesis): on the 1,330 held-out MMMU-Pro items, a pre-generation probe on [last prompt token ; mean of the image tokens]
   has a higher AUROC for "Qwen wrong" than the last-token probe trained the same way on the same new states. PASS if the paired
   bootstrap 95% CI lower bound > 0 (2,000 resamples over items). Training data: MMMU-Pro pilot + VMMU H + X (as the 09/10 probe);
   layer and C chosen by 5-fold CV on the training data only. Also reported: mean-image-only, mean-text-only, VMMU-only check skipped.
B2 (descriptive): the FROZEN Dò-trước probe applied to states read with a white page image; AUROC (labels from the real-image runs)
   vs the same probe on the real-image states, on held-out MMMU-Pro and VMMU T.
B3 (descriptive): Dò-sau within item. For items with both right and wrong sampled traces (E9), the share of (wrong, right) trace pairs
   of the same item where the wrong trace gets the higher risk (0.5 = chance), bootstrap over items; same for "Độ tự tin" (probability
   of the chosen letter at the answer position, from the same forward pass) and thinking length.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

PD = ap.PD
LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
RNG = np.random.default_rng(3407)
B = 2000


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def load(sub, run, ids):
    out = {}
    d = PD / sub / run.replace("/", "__")
    for s in ids:
        f = d / f"{s}.npz"
        if f.exists():
            z = np.load(f)
            out[s] = {k: z[k] for k in z.files}
    return out


def wrong(pr, s):
    return float(not data.as_bool(pr[s]["is_correct"]))


def boot_auc(y, s):
    v = [roc_auc_score(y[i], s[i]) for i in (RNG.integers(0, len(y), len(y)) for _ in range(B)) if 0 < y[i].sum() < len(i)]
    return roc_auc_score(y, s), np.percentile(v, [2.5, 97.5])


def boot_diff(y, a, b):
    d = []
    for _ in range(B):
        i = RNG.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5]), float((d <= 0).mean())


def b1():
    pilot, held = ap.ids_file("mmmu_pilot_ids.txt"), ap.ids_file("mmmu_heldout_ids.txt")
    runs = [("E4/thinking/C0", pilot, True), ("E1/thinking/C0", [r["sample_id"] for r in data.read_set("H")], True),
            ("E5/thinking/C0", [r["sample_id"] for r in data.read_set("X")], True), ("E4/thinking/C0", held, False)]
    tr, te = [], []
    for run, ids, is_tr in runs:
        pr = ap.preds(run)
        for s, z in load("states_pool", run, ids).items():
            if s in pr:
                (tr if is_tr else te).append((z["H"][0].astype(np.float32), z["P"].astype(np.float32), wrong(pr, s)))
    ytr, yte = np.array([t[2] for t in tr]), np.array([t[2] for t in te])
    feats = {
        "Token cuối (như bộ dò hiện tại)": lambda h, p: h,
        "Token cuối + trung bình token ảnh": lambda h, p: np.concatenate([h, p[0]], -1),
        "Trung bình token ảnh": lambda h, p: p[0],
        "Trung bình token chữ của đề": lambda h, p: p[1],
    }
    sc = {}
    rows = []
    for name, f in feats.items():
        Xtr = [np.stack([f(h, p)[l] for h, p, _ in tr]) for l in range(len(LAYERS))]
        li, C, m, cv = ap.fit_probe(Xtr, ytr)
        s = m.predict_proba(np.stack([f(h, p)[li] for h, p, _ in te]))[:, 1]
        sc[name] = s
        a, c = boot_auc(yte, s)
        rows.append(f"| {name} | lớp {LAYERS[li]}, C = {C} | {f3(cv)} | {f3(a)} [{f3(c[0])}; {f3(c[1])}] |")
    d, ci, p = boot_diff(yte, sc["Token cuối + trung bình token ảnh"], sc["Token cuối (như bộ dò hiện tại)"])
    ok = ci[0] > 0
    L = ["# B1: bộ dò gộp token trước khi nghĩ (kế hoạch 30/10)", "",
         f"Học {len(tr)} câu (MMMU-Pro phần thử + VMMU H + X), chấm {len(te)} câu MMMU-Pro giữ riêng; trạng thái đọc lại bf16 trên Modal (L4, A10G hoặc L40S; cổng 30 câu: tương quan 0,999).", "",
         "| Đầu vào bộ dò | Chọn trên tập học | Kiểm định chéo (tập học) | AUROC giữ riêng [KTC 95%] |", "|---|---|---|---|"] + rows + [
         "", f"Giả thuyết B1: (token cuối + trung bình token ảnh) − (token cuối) = {d:+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}], p một phía {p:.4f} "
         f"⇒ **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**.", ""]
    return "plan_b1_pool.md", L


def b2():
    dt = RiskProbe.load("do_truoc")
    li = LAYERS.index(dt.layer)
    held = ap.ids_file("mmmu_heldout_ids.txt")
    T = [r["sample_id"] for r in data.read_set("T")]
    L = ["# B2: Dò-trước khi thay ảnh đề bằng ảnh trắng (kế hoạch 30/10, mô tả)", "",
         "Bộ dò Dò-trước đóng băng. Nhãn: Qwen sai ở lần giải với ảnh thật. 'Ảnh thật' = trạng thái đã lưu (đọc bf16/fp16 trước đây).", "",
         "| Tập | Số câu | AUROC, ảnh thật [KTC 95%] | AUROC, ảnh trắng [KTC 95%] | Hiệu [KTC 95%] |", "|---|---|---|---|---|"]
    for name, run, ids, real_sub in (("MMMU-Pro giữ riêng", "E4/thinking/C0", held, "states"), ("VMMU kiểm tra (T)", "E3/thinking/C0", T, "states")):
        pr = ap.preds(run)
        blank, real = load("states_blank", run, ids), load(real_sub, run, ids)
        ss = [s for s in ids if s in blank and s in real and s in pr]
        y = np.array([wrong(pr, s) for s in ss])
        rr = np.array([float(dt.risk(real[s]["H"][0, li].astype(np.float32))) for s in ss])
        rb = np.array([float(dt.risk(blank[s]["H"][0, li].astype(np.float32))) for s in ss])
        a, ca = boot_auc(y, rr); b, cb = boot_auc(y, rb); d, cd, _ = boot_diff(y, rr, rb)
        L.append(f"| {name} | {len(ss)} | {f3(a)} [{f3(ca[0])}; {f3(ca[1])}] | {f3(b)} [{f3(cb[0])}; {f3(cb[1])}] | {d:+.3f} [{cd[0]:+.3f}; {cd[1]:+.3f}] |")
    L += ["", "Đối chứng chỉ dùng câu hỏi (môn + độ dài đề) đã chấm trước đây: 0,589 (MMMU-Pro giữ riêng).", ""]
    return "plan_b2_blank.md", L


def b3():
    ds = RiskProbe.load("do_sau")
    li = LAYERS.index(ds.layer)
    rows = {}
    for k in range(1, 5):
        run = f"E9/thinking/SC{k}"
        pr = ap.preds(run)
        for s, z in load("states_b3", run, list(pr)).items():
            r = pr[s]
            letters = json.loads(str(z["letters"]))
            pa = (r.get("parsed_answer") or "").strip()
            conf = letters.get(pa[:1], 0.0) if pa else 0.0
            rows.setdefault(s, []).append({"wrong": wrong(pr, s), "risk": float(ds.risk(z["H"][4, li].astype(np.float32))),
                                           "conf": -conf, "len": float(r.get("completion_tokens") or 0)})
    mixed = {s: v for s, v in rows.items() if 0 < sum(x["wrong"] for x in v) < len(v)}
    items = sorted(mixed)

    def conc(key, idx):
        num = den = 0.0
        for s in idx:
            v = mixed[s]
            W = [x[key] for x in v if x["wrong"]]; R = [x[key] for x in v if not x["wrong"]]
            for w in W:
                for r_ in R:
                    num += 1.0 if w > r_ else 0.5 if w == r_ else 0.0
                    den += 1
        return num / den

    L = ["# B3: Dò-sau trong cùng một câu (kế hoạch 30/10, mô tả)", "",
         f"Lời giải có trạng thái: {sum(len(v) for v in rows.values())} của {len(rows)} câu; câu có cả lời giải đúng và sai: {len(items)}.",
         "Chỉ số: tỉ lệ cặp (lời giải sai, lời giải đúng) **của cùng một câu** mà lời giải sai bị chấm rủi ro cao hơn (0,5 = đoán bừa).", "",
         "| Tín hiệu | Trong cùng câu [KTC 95%, bootstrap theo câu] |", "|---|---|"]
    for name, key in (("Dò-sau", "risk"), ("Độ tự tin (thấp = rủi ro)", "conf"), ("Độ dài suy nghĩ", "len")):
        pt = conc(key, items)
        bs = [conc(key, [items[i] for i in RNG.integers(0, len(items), len(items))]) for _ in range(B)]
        L.append(f"| {name} | {f3(pt)} [{f3(np.percentile(bs, 2.5))}; {f3(np.percentile(bs, 97.5))}] |")
    allv = [x for v in rows.values() for x in v]
    y = np.array([x["wrong"] for x in allv])
    L += ["", f"Để so, gộp mọi lời giải (không khống chế câu): Dò-sau AUROC {f3(roc_auc_score(y, [x['risk'] for x in allv]))}.", ""]
    return "plan_b3_within.md", L


if __name__ == "__main__":
    name, L = {"b1": b1, "b2": b2, "b3": b3}[sys.argv[1]]()
    (paths.TABLES_DIR / "viega" / name).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
