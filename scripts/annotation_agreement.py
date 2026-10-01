"""Agreement between human and LLM-judge labels (codebook v2 families, see docs/annotation_codebook_v2.md §2).

Usage:
    python scripts/annotation_agreement.py gold                      # LLM vs v1 gold sheet (calibration)
    python scripts/annotation_agreement.py v2 path/to/human.csv      # LLM vs human v2 export
    python scripts/annotation_agreement.py pair a.csv b.csv          # human vs human (inter/intra-rater)
Writes tables to results/thesis/tables/annotation/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, stats  # noqa: E402

OUT = paths.TABLES_DIR / "annotation"
LABELS = paths.RESULTS_DIR / "labels"

# codebook v2 §2 (E2/E3 split by scope); v1 labels map to the coarse level only
FAMILY = {"E1-T": "INTEGRATION", "E1-V": "VISUAL_EVIDENCE", "E4": "VISUAL_EVIDENCE", "E5": "REASONING", "EK": "KNOWLEDGE",
          "E8": "NON_CONVERGENCE", "E6": "OTHER", "E7": "OTHER"}
COARSE = {"INTEGRATION": "PERCEPTION_OR_EVIDENCE", "VISUAL_EVIDENCE": "PERCEPTION_OR_EVIDENCE", "REASONING": "REASONING",
          "KNOWLEDGE": "KNOWLEDGE", "NON_CONVERGENCE": "NON_CONVERGENCE", "OTHER": "OTHER"}
V1_COARSE = {"E1": "PERCEPTION_OR_EVIDENCE", "E2": "PERCEPTION_OR_EVIDENCE", "E3": "PERCEPTION_OR_EVIDENCE", "E4": "PERCEPTION_OR_EVIDENCE",
             "E5": "REASONING", "E6": "OTHER", "E7": "OTHER"}


def family(primary: str, scope: str = "-") -> str | None:
    if primary == "E2/E3":
        return "INTEGRATION" if scope == "TEXT" else "VISUAL_EVIDENCE"
    return FAMILY.get(primary)


def load_llm(source: str, model: str = "gemini_flash") -> pd.DataFrame:
    df = pd.DataFrame(data.load_jsonl(LABELS / f"judge_{model}_{source}.jsonl")).drop_duplicates("sample_id", keep="last").set_index("sample_id")
    df["family"] = [family(p, s) for p, s in zip(df.primary_failure.fillna(""), df.e2e3_scope.fillna("-"))]
    df["coarse"] = df.family.map(COARSE)
    df["valid"] = df.item_validity.eq("VALID")
    return df


def load_human_v2(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig").drop_duplicates("sample_id", keep="last").set_index("sample_id")
    df["e2e3_scope"] = df.e2e3_scope.fillna("-")
    df["family"] = [family(p, s) for p, s in zip(df.primary_failure.fillna(""), df.e2e3_scope)]
    df["coarse"] = df.family.map(COARSE)
    df["valid"] = df.item_validity.eq("VALID")
    return df


def kappa_block(a: pd.Series, b: pd.Series, name: str) -> dict:
    common = a.dropna().index.intersection(b.dropna().index)
    if len(common) < 5 or len(set(a[common]) | set(b[common])) < 2:
        return {"comparison": name, "n": len(common), "kappa": None}
    k = stats.kappa_bootstrap(a[common].tolist(), b[common].tolist(), n_boot=2000)
    agree = float((a[common] == b[common]).mean())
    return {"comparison": name, "n": len(common), "raw_agreement": round(agree, 3), "kappa": round(k["estimate"], 3),
            "ci_low": round(k["ci_low"], 3), "ci_high": round(k["ci_high"], 3)}


def save(rows, conf: dict, tag: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"agreement_{tag}.csv", index=False)
    for k, v in conf.items():
        v.to_csv(OUT / f"confusion_{tag}_{k}.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    for k, v in conf.items():
        print(f"\n-- {k}\n{v}")


def gold() -> None:
    g = pd.read_csv(paths.GOLD_ANNOTATIONS, encoding="utf-8-sig")
    g = g[g.case_type == "FAILURE"].set_index("sample_id")
    llm = load_llm("gold")
    human_questionable = g.H2_primary_failure.eq("CORRECT_CONTROL") | g.item_issue.eq("questionable_ground_truth")
    human_coarse = g.H2_primary_failure.map(V1_COARSE)  # NaN for UNCERTAIN / CORRECT_CONTROL
    rows = [
        kappa_block(human_questionable.map({True: "QUESTIONABLE", False: "VALID"}), llm.valid.map({True: "VALID", False: "QUESTIONABLE"}), "item validity (168 failures)"),
        kappa_block(human_coarse, llm.coarse, "coarse family on human-definitive v1 labels"),
    ]
    real = g[~human_questionable]
    llm_on_uncertain = llm.loc[llm.index.intersection(real[real.H2_primary_failure.eq("UNCERTAIN")].index)]
    conf = {
        "validity": pd.crosstab(human_questionable.rename("human_questionable"), (~llm.valid).rename("llm_questionable")),
        "coarse": pd.crosstab(human_coarse.rename("human_v1"), llm.coarse.rename("llm_v2")),
        "llm_labels_where_human_uncertain": llm_on_uncertain.primary_failure.value_counts().to_frame(),
    }
    rows.append({"comparison": "LLM UNCERTAIN rate where human v1 UNCERTAIN", "n": len(llm_on_uncertain),
                 "raw_agreement": round(float(llm_on_uncertain.primary_failure.eq("UNCERTAIN").mean()), 3) if len(llm_on_uncertain) else None})
    save(rows, conf, "gold_v1_vs_llm")


def v2(human_csv: str) -> None:
    h, llm = load_human_v2(human_csv), load_llm("v2")
    rows = [kappa_block(h.valid.astype(str), llm.valid.astype(str), "item validity"),
            kappa_block(h.family, llm.family, "family (v2)"), kappa_block(h.coarse, llm.coarse, "coarse family"),
            kappa_block(h.minimal_intervention, llm.minimal_intervention, "minimal intervention")]
    conf = {"family": pd.crosstab(h.family.rename("human"), llm.family.rename("llm"))}
    save(rows, conf, "v2_human_vs_llm")


def pair(a_csv: str, b_csv: str) -> None:
    a, b = load_human_v2(a_csv), load_human_v2(b_csv)
    rows = [kappa_block(a.valid.astype(str), b.valid.astype(str), "item validity"), kappa_block(a.family, b.family, "family (v2)"),
            kappa_block(a.coarse, b.coarse, "coarse family"), kappa_block(a.confidence, b.confidence, "confidence")]
    save(rows, {"family": pd.crosstab(a.family.rename("A"), b.family.rename("B"))}, f"pair_{Path(a_csv).stem}_vs_{Path(b_csv).stem}")


if __name__ == "__main__":
    {"gold": lambda: gold(), "v2": lambda: v2(sys.argv[2]), "pair": lambda: pair(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
