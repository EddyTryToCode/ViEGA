"""Merge Claude's prelabels with the human review into the final label table used in the analyses.

Run: python scripts/finalize_annotations.py diagnosis/annotations_v2/exports/review_<name>_<ts>.csv
Writes results/thesis/labels/annotation_final_v2.csv and prints a summary.
in_primary = GT verified AND a model failure label (not UNCERTAIN / NOT_A_MODEL_FAILURE) AND reviewer did not flag the item.
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402

A = paths.BASE_DIR / "diagnosis" / "annotations_v2"
FAMILY = {"E1-T": "INTEGRATION", "E1-V": "VISUAL_EVIDENCE", "E4": "VISUAL_EVIDENCE", "E5": "REASONING", "EK": "KNOWLEDGE",
          "E8": "NON_CONVERGENCE", "E6": "OTHER"}
# Reviewer notes that change the GT status (documented decisions, see notes column).
GT_OVERRIDES = {"17": ("verified", "Người duyệt xác nhận GT 4 (mô tô bật xi nhan phải → cả hai xe sai)."),
                "28": ("contested", "Người duyệt: biển là W.205 (giao nhau cùng cấp), không phải W.207 → kết luận 'GT sai' của Claude không còn chắc; loại khỏi mọi phân tích chính.")}


def main(review_csv: str) -> None:
    labels = {r["sample_id"]: r for r in csv.DictReader(open(A / "claude" / "prelabels_full100_for_review.csv", encoding="utf-8-sig"))}
    review = list(csv.DictReader(open(review_csv, encoding="utf-8-sig")))
    out = []
    for r in review:
        lab = labels[r["sample_id"]]
        gt_status, gt_note = GT_OVERRIDES.get(r["no"], (r["gt_status"], ""))
        primary = r["q2_alternative"] if r["q2_primary"] == "disagree" and r["q2_alternative"] else lab["primary_failure"]
        fam = "E2/E3-" + lab["e2e3_scope"] if primary == "E2/E3" else primary
        family = {"E2/E3-VISUAL": "VISUAL_EVIDENCE", "E2/E3-TEXT": "INTEGRATION"}.get(fam, FAMILY.get(primary, "EXCLUDED"))
        in_primary = (gt_status == "verified" and family != "EXCLUDED" and r["q2_primary"] == "agree" and r["q3_item"] == "ok")
        out.append({"no": r["no"], "sample_id": r["sample_id"], "gt_status": gt_status, "item_validity": lab["item_validity"],
                    "primary_failure": primary, "e2e3_scope": lab["e2e3_scope"], "secondary_failure": lab["secondary_failure"],
                    "family": family, "minimal_intervention": lab["minimal_intervention"], "confidence": lab["confidence"],
                    "evidence_quote": lab["evidence_quote"], "claude_notes": lab["notes"],
                    "review_quote_correct": r["q1_quote_correct"], "review_primary": r["q2_primary"], "review_item": r["q3_item"],
                    "review_note": " ".join(x for x in (r["note"], gt_note) if x), "reviewer": r["reviewer"], "in_primary": in_primary})
    dst = paths.RESULTS_DIR / "labels" / "annotation_final_v2.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    rv = [o for o in out if o["gt_status"] != "confirmed_wrong"]
    print(f"wrote {dst}: {len(out)} items")
    print("review acceptance (excl. auto-confirmed GT errors): quote", collections.Counter(o["review_quote_correct"] for o in rv),
          "| primary", collections.Counter(o["review_primary"] for o in rv))
    prim = [o for o in out if o["in_primary"]]
    print(f"primary analysis set: {len(prim)} items; families", dict(collections.Counter(o["family"] for o in prim).most_common()))
    print("primary failures", dict(collections.Counter(o["primary_failure"] for o in prim).most_common()))
    print("gt_status", dict(collections.Counter(o["gt_status"] for o in out)))


if __name__ == "__main__":
    main(sys.argv[1])
