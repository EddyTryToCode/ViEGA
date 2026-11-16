"""Part D of docs/plan_30_10.md (three ReLope-style evaluations), written 29/10/2026 BEFORE scoring. Run once:
  python scripts/analyze_plan_d.py   -> results/thesis/tables/viega/plan_d_relope_eval.md

D1 (hypothesis): probes trained ONLY on the 400 MMMU-Pro pilot items (English pages) still rank Vietnamese VMMU items: AUROC 95% CI
   lower bound > 0.5 for (i) Dò-trước on the unused VMMU part (main subset of vmmu_pre_routing.md) and (ii) Dò-sau on VMMU T. Also
   reported: a probe trained on 400 VMMU items (random from H + X, seed 3407) and the current mixed probe, same test sets.
D2 (descriptive): route the k = 20/40/60% riskiest items to Gemini; combined accuracy and share of Gemini cost saved vs Gemini on all.
D3 (descriptive): ECE (15 equal-width bins) and Brier of the agent's probes vs a constant = training error rate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
import analyze_vmmu_pre as vp  # noqa: E402
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
B = 2000


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def ci_auc(y, s, seed=3407):
    rng = np.random.default_rng(seed)
    v = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B)) if 0 < y[i].sum() < len(i)]
    return roc_auc_score(y, s), np.percentile(v, 2.5), np.percentile(v, 97.5)


def wrong(pr, ids):
    return np.array([float(not data.as_bool(pr[s]["is_correct"])) for s in ids])


def layers_of(st, ids, pos):
    return [np.stack([st[s][0][ap.POS.index(pos), li] for s in ids]) for li in range(len(LAYERS))]


def main():
    st_dir = ap.PD / "states"
    pilot, held = ap.ids_file("mmmu_pilot_ids.txt"), ap.ids_file("mmmu_heldout_ids.txt")
    mm = ap.preds("E4/thinking/C0")
    st_mm = ap.load_states(st_dir, "E4/thinking/C0", pilot + held)
    sets = {k: ([r["sample_id"] for r in data.read_set(k)], ap.preds(run)) for k, run in
            (("H", "E1/thinking/C0"), ("X", "E5/thinking/C0"), ("T", "E3/thinking/C0"))}
    st_v = {k: ap.load_states(st_dir, run, sets[k][0]) for k, run in
            (("H", "E1/thinking/C0"), ("X", "E5/thinking/C0"), ("T", "E3/thinking/C0"))}

    # unused VMMU part, main subset exactly as vmmu_pre_routing.md (other backend and bad keys dropped)
    base = vp.jl(paths.BASELINE_THINKING_PREDICTIONS)
    gem_v = vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    used = set()
    for k in "HXTF":
        used |= {r["sample_id"] for r in data.read_set(k)}
    excl = vp.gt_excluded()
    un = {}
    for s in base:
        if s in used or s in excl or base[s].get("backend") != "llama.cpp":
            continue
        f = ap.PD / "states_vmmu_pre" / "BASE__thinking__C0" / f"{s}.npz"
        if f.exists():
            un[s] = np.load(f)["H"][0].astype(np.float32)
    un_ids = sorted(un)
    y_un = wrong(base, un_ids)
    X_un = [np.stack([un[s][li] for s in un_ids]) for li in range(len(LAYERS))]

    t_ids = [s for s in sets["T"][0] if s in st_v["T"]]
    y_t = wrong(sets["T"][1], t_ids)

    # training sets
    p_ids = [s for s in pilot if s in st_mm]
    hx = [("H", s) for s in sets["H"][0] if s in st_v["H"]] + [("X", s) for s in sets["X"][0] if s in st_v["X"]]
    rng = np.random.default_rng(3407)
    hx400 = [hx[i] for i in sorted(rng.choice(len(hx), 400, replace=False))]

    def train(src, pos):
        if src == "MMMU-Pro 400":
            Xs, y = layers_of(st_mm, p_ids, pos), wrong(mm, p_ids)
        else:
            Xs = [np.stack([st_v[k][s][0][ap.POS.index(pos), li] for k, s in hx400]) for li in range(len(LAYERS))]
            y = np.array([float(not data.as_bool(sets[k][1][s]["is_correct"])) for k, s in hx400])
        return ap.fit_probe(Xs, y)

    L = ["# Phần D: ba phép đánh giá theo ReLope (kế hoạch 30/10)", "",
         f"Tập chấm: VMMU chưa dùng (bản chính) {len(un_ids)} câu, tỉ lệ Qwen sai {y_un.mean():.3f}; VMMU T {len(t_ids)} câu; "
         f"MMMU-Pro giữ riêng {len([s for s in held if s in st_mm])} câu.", "",
         "## D1. Học trên đề tiếng Anh, chấm đề tiếng Việt", "",
         "| Bộ dò | Học trên | Lớp, C (chọn trên tập học) | VMMU chưa dùng [KTC 95%] | VMMU T [KTC 95%] |", "|---|---|---|---|---|"]
    d1 = {}
    for name, pos in (("Dò-trước", "pre"), ("Dò-sau", "end")):
        for src in ("MMMU-Pro 400", "VMMU 400 (H + X)"):
            li, C, m, cv = train(src, pos)
            cu = "—"
            if pos == "pre":
                a, lo, hi = ci_auc(y_un, m.predict_proba(X_un[li])[:, 1]); cu = f"{f3(a)} [{f3(lo)}; {f3(hi)}]"
                d1[(name, src, "un")] = lo
            Xt = np.stack([st_v["T"][s][0][ap.POS.index(pos), li] for s in t_ids])
            a, lo, hi = ci_auc(y_t, m.predict_proba(Xt)[:, 1]); d1[(name, src, "T")] = lo
            L.append(f"| {name} | {src} | lớp {LAYERS[li]}, C = {C} (CV {f3(cv)}) | {cu} | {f3(a)} [{f3(lo)}; {f3(hi)}] |")
        probe = RiskProbe.load("do_truoc" if pos == "pre" else "do_sau")
        li = LAYERS.index(probe.layer)
        cu = "—"
        if pos == "pre":
            a, lo, hi = ci_auc(y_un, probe.risk(X_un[li])); cu = f"{f3(a)} [{f3(lo)}; {f3(hi)}]"
        a, lo, hi = ci_auc(y_t, probe.risk(np.stack([st_v["T"][s][0][ap.POS.index(pos), li] for s in t_ids])))
        L.append(f"| {name} | trộn 1.160 (bộ dò hiện tại) | lớp {probe.layer}, C = {probe.meta['C']} | {cu} | {f3(a)} [{f3(lo)}; {f3(hi)}] |")
    ok = d1[("Dò-trước", "MMMU-Pro 400", "un")] > 0.5 and d1[("Dò-sau", "MMMU-Pro 400", "T")] > 0.5
    L += ["", f"Giả thuyết D1 (bộ dò chỉ học MMMU-Pro: cận dưới AUROC > 0,5 cho Dò-trước trên VMMU chưa dùng = "
          f"{f3(d1[('Dò-trước', 'MMMU-Pro 400', 'un')])} và Dò-sau trên VMMU T = {f3(d1[('Dò-sau', 'MMMU-Pro 400', 'T')])}) "
          f"⇒ **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**.", ""]

    # D2 routing at fixed rates, with cost
    gem_m = ap.preds("E4/gemini_flash/C0")
    h_ids = [s for s in held if s in st_mm and s in gem_m]
    dt, ds = RiskProbe.load("do_truoc"), RiskProbe.load("do_sau")
    Xp = np.stack([st_mm[s][0][0, LAYERS.index(dt.layer)] for s in h_ids])
    Xe = np.stack([st_mm[s][0][4, LAYERS.index(ds.layer)] for s in h_ids])

    def route_rows(title, ids, qok, gok, cost, scores):
        rows = [f"### {title}", "", f"Qwen một mình {qok.mean():.3f}; Gemini một mình {gok.mean():.3f}; {len(ids)} câu.", "",
                "| Điểm rủi ro | k = 20%: đúng / tiết kiệm | k = 40% | k = 60% |", "|---|---|---|---|"]
        n = len(ids)
        oracle = (qok == 0) * 2.0 + (gok == 1) * 1.0  # Qwen wrong & Gemini right first
        r = np.random.default_rng(3407)
        for name, s in list(scores.items()) + [("Ngẫu nhiên (trung bình 200 lần)", None), ("Lý tưởng (biết trước)", oracle)]:
            cells = []
            for k in (0.2, 0.4, 0.6):
                m_ = int(round(k * n))
                if s is None:
                    acc, sav = [], []
                    for _ in range(200):
                        sel = np.zeros(n, bool); sel[r.choice(n, m_, replace=False)] = True
                        acc.append(np.where(sel, gok, qok).mean()); sav.append(1 - cost[sel].sum() / cost.sum())
                    acc, sav = np.mean(acc), np.mean(sav)
                else:
                    sel = np.zeros(n, bool); sel[np.argsort(-s, kind="stable")[:m_]] = True
                    acc, sav = np.where(sel, gok, qok).mean(), 1 - cost[sel].sum() / cost.sum()
                cells.append(f"{f3(acc)} / {100 * sav:.0f}%".replace(".", ","))
            rows.append(f"| {name} | " + " | ".join(cells) + " |")
        return rows + [""]

    L += ["## D2. Chuyển k% câu rủi ro nhất sang Gemini: độ chính xác kết hợp / phần chi phí Gemini tiết kiệm", "",
          "Tiết kiệm = 1 − (chi phí Gemini của các câu được chuyển) / (chi phí Gemini nếu gọi cho mọi câu), theo chi phí thật từng câu.", ""]
    L += route_rows("MMMU-Pro giữ riêng", h_ids, 1 - wrong(mm, h_ids), np.array([float(data.as_bool(gem_m[s]["is_correct"])) for s in h_ids]),
                    np.array([float(gem_m[s].get("cost_usd") or 0) for s in h_ids]),
                    {"Dò-trước": dt.risk(Xp), "Dò-sau": ds.risk(Xe)})
    u2 = [i for i, s in enumerate(un_ids) if s in gem_v]
    L += route_rows("VMMU chưa dùng (chỉ Dò-trước: chưa có trạng thái sau khi nghĩ)", [un_ids[i] for i in u2], 1 - y_un[u2],
                    np.array([float(data.as_bool(gem_v[un_ids[i]]["is_correct"])) for i in u2]),
                    np.array([float(gem_v[un_ids[i]].get("total_cost_usd") or 0) for i in u2]),
                    {"Dò-trước": dt.risk(X_un[LAYERS.index(dt.layer)][u2])})

    # D3 calibration
    tr_rate = np.concatenate([wrong(mm, p_ids)] + [wrong(sets[k][1], [s for s in sets[k][0] if s in st_v[k]]) for k in "HX"]).mean()

    def ece(y, p, nb=15):
        b = np.minimum((p * nb).astype(int), nb - 1)
        return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())

    L += ["## D3. Độ khớp xác suất (ECE 15 khoảng đều; Brier). Thấp hơn là tốt hơn.", "",
          f"Điểm hằng = tỉ lệ sai trên tập học của bộ dò ({f3(tr_rate)}).", "",
          "| Tập | Điểm | Tỉ lệ sai thật | Rủi ro trung bình | ECE | Brier |", "|---|---|---|---|---|---|"]
    Xt_p = np.stack([st_v["T"][s][0][0, LAYERS.index(dt.layer)] for s in t_ids])
    Xt_e = np.stack([st_v["T"][s][0][4, LAYERS.index(ds.layer)] for s in t_ids])
    y_h = wrong(mm, h_ids)
    for tname, y, cands in (("MMMU-Pro giữ riêng", y_h, (("Dò-trước", dt.risk(Xp)), ("Dò-sau", ds.risk(Xe)))),
                            ("VMMU T", y_t, (("Dò-trước", dt.risk(Xt_p)), ("Dò-sau", ds.risk(Xt_e)))),
                            ("VMMU chưa dùng", y_un, (("Dò-trước", dt.risk(X_un[LAYERS.index(dt.layer)])),))):
        for name, p in list(cands) + [("Điểm hằng", np.full(len(y), tr_rate))]:
            p = np.asarray(p, float)
            L.append(f"| {tname} | {name} | {f3(y.mean())} | {f3(p.mean())} | {f3(ece(y, p))} | {f3(((p - y) ** 2).mean())} |")
    L.append("")
    out = paths.TABLES_DIR / "viega" / "plan_d_relope_eval.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
