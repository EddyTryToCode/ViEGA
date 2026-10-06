"""VMMU items, diagnostic sets and input variants for the counterfactual ladder.

Design notes:
- Items carry only what the model may see (page image, answer instruction) plus evaluator
  metadata kept separate by convention (ground_truth, subject). IDs contain the answer
  (``_key_<GT>_``) and must never be placed into prompts.
- Variants decompose an integrated page into (question_text, crop_image, description).
  ``human`` variants come from VMMU's own ``cropped_random_subset_*`` files (210 items);
  ``auto`` variants are generated and stored in ``results/thesis/variants/auto_variants.jsonl``.
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pyarrow.parquet as pq
from PIL import Image

from src.thesis import paths

DESCRIPTION_MARKER = "Mô tả của hình ảnh được cung cấp:"


# ---------------------------------------------------------------------------
# Generic IO
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    """Index a prediction JSONL by sample_id (falls back to 'id')."""
    return {(r.get("sample_id") or r["id"]): r for r in load_jsonl(path)}


def is_correct(record: Dict[str, Any]) -> bool:
    value = record.get("is_correct", record.get("correct"))
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


# ---------------------------------------------------------------------------
# VMMU parquet access
# ---------------------------------------------------------------------------
def parquet_files(split: str) -> List[Path]:
    files = sorted(paths.DATA_DIR.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards for split '{split}' in {paths.DATA_DIR}")
    return files


def read_rows(split: str, ids: Optional[Iterable[str]] = None, columns: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Read rows of a VMMU split, optionally restricted to a set of IDs (pushed down to pyarrow)."""
    id_list = sorted(set(ids)) if ids is not None else None
    rows: List[Dict[str, Any]] = []
    for f in parquet_files(split):
        filters = [("ID", "in", id_list)] if id_list is not None else None
        table = pq.read_table(f, columns=list(columns) if columns else None, filters=filters)
        rows.extend(table.to_pylist())
    return rows


def image_bytes(image_obj: Any) -> Optional[bytes]:
    if image_obj is None:
        return None
    if isinstance(image_obj, (bytes, bytearray)):
        return bytes(image_obj)
    if isinstance(image_obj, dict) and image_obj.get("bytes") is not None:
        return image_obj["bytes"]
    raise TypeError(f"Unsupported image object: {type(image_obj)}")


def answer_instruction(full_vqa_prompt: str) -> str:
    """Extract the answer-format sentence from a full_vqa prompt.

    'Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án ... ví dụ: {Z}.' -> 'Ghi đáp án ... ví dụ: {Z}.'
    """
    head, sep, tail = full_vqa_prompt.partition("trong hình.")
    if not sep:
        raise ValueError(f"Unexpected VMMU prompt format: {full_vqa_prompt!r}")
    return tail.strip()


@dataclass
class Item:
    """One benchmark question. ``page_image`` is the integrated page (condition C0)."""

    sample_id: str
    subject: str
    ground_truth: str
    multiple_question: bool
    prompt: str  # original full_vqa vn_prompt (C0)
    page_image: Optional[bytes] = field(default=None, repr=False)

    @property
    def instruction(self) -> str:
        return answer_instruction(self.prompt)


MMMU_PRO_SPLIT, MMMU_PRO_PREFIX = "mmmu_pro_vision", "MMMUPro_"  # set M (scripts/build_mmmu_pro_set.py)


def split_rows(ids: Iterable[str], columns: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows for VMMU ids (full_vqa) and MMMU-Pro ids (set M) alike."""
    ids = list(ids)
    mmmu = [i for i in ids if i.startswith(MMMU_PRO_PREFIX)]
    vmmu = [i for i in ids if not i.startswith(MMMU_PRO_PREFIX)]
    return (read_rows("full_vqa", ids=vmmu, columns=columns) if vmmu else []) + \
        (read_rows(MMMU_PRO_SPLIT, ids=mmmu, columns=columns) if mmmu else [])


def load_items(ids: Iterable[str], with_images: bool = True) -> Dict[str, Item]:
    ids = list(ids)
    columns = ["ID", "vn_prompt", "ground_truth", "subject", "multiple_question"] + (["image"] if with_images else [])
    items: Dict[str, Item] = {}
    for row in split_rows(ids, columns):
        items[row["ID"]] = Item(
            sample_id=row["ID"],
            subject=row["subject"],
            ground_truth=str(row["ground_truth"]).strip(),
            multiple_question=as_bool(row["multiple_question"]),
            prompt=row["vn_prompt"],
            page_image=image_bytes(row.get("image")) if with_images else None,
        )
    missing = set(ids) - set(items)
    if missing:
        raise KeyError(f"{len(missing)} ids not found in full_vqa, e.g. {sorted(missing)[:3]}")
    return items


# ---------------------------------------------------------------------------
# Variants (question text / crop / description)
# ---------------------------------------------------------------------------
@dataclass
class Variant:
    sample_id: str
    source: str  # 'human' | 'auto'
    question_text: str
    crop_image: Optional[bytes] = field(default=None, repr=False)
    description: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def _strip_last_line(text: str) -> str:
    return text.strip().rsplit("\n", 1)[0].strip()


def load_human_variants(with_images: bool = True) -> Dict[str, Variant]:
    """Parse VMMU's cropped_random_subset_vqa(_description) into Variants (210 items)."""
    cols = ["ID", "vn_prompt"] + (["image"] if with_images else [])
    cropped = {r["ID"]: r for r in read_rows("cropped_random_subset_vqa", columns=cols)}
    described = {r["ID"]: r["vn_prompt"] for r in read_rows("cropped_random_subset_vqa_description", columns=["ID", "vn_prompt"])}
    variants: Dict[str, Variant] = {}
    for sid, row in cropped.items():
        question = _strip_last_line(row["vn_prompt"])
        desc_prompt = described[sid]
        idx = desc_prompt.find(DESCRIPTION_MARKER)
        if idx < 0:
            raise ValueError(f"Description marker missing for {sid}")
        description = _strip_last_line(desc_prompt[idx + len(DESCRIPTION_MARKER):])
        variants[sid] = Variant(
            sample_id=sid,
            source="human",
            question_text=question,
            crop_image=image_bytes(row.get("image")) if with_images else None,
            description=description,
        )
    return variants


def crop_image(page: bytes, bbox_xyxy_1000: Sequence[float], pad: float = 0.02) -> bytes:
    """Crop a page by a bbox in 0-1000 normalized [x0, y0, x1, y1] coordinates (PNG out)."""
    img = Image.open(io.BytesIO(page)).convert("RGB")
    w, h = img.size
    x0, y0, x1, y1 = [float(v) / 1000.0 for v in bbox_xyxy_1000]
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    box = (
        max(0, math.floor((x0 - pad) * w)),
        max(0, math.floor((y0 - pad) * h)),
        min(w, math.ceil((x1 + pad) * w)),
        min(h, math.ceil((y1 + pad) * h)),
    )
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        raise ValueError(f"Degenerate crop box {box} for bbox {bbox_xyxy_1000}")
    buf = io.BytesIO()
    img.crop(box).save(buf, format="PNG")
    return buf.getvalue()


def load_auto_variants(items: Dict[str, Item], path: Optional[Path] = None) -> Dict[str, Variant]:
    """Load generated variants; crops are materialized from the page image on the fly."""
    path = path or paths.VARIANTS_DIR / "auto_variants.jsonl"
    variants: Dict[str, Variant] = {}
    for rec in load_jsonl(path):
        sid = rec["sample_id"]
        if sid not in items or rec.get("excluded"):
            continue
        crop = None
        if rec.get("visual_bbox") and items[sid].page_image is not None:
            crop = crop_image(items[sid].page_image, rec["visual_bbox"])
        variants[sid] = Variant(
            sample_id=sid,
            source="auto",
            question_text=rec["question_text"],
            crop_image=crop,
            description=rec.get("neutral_description"),
            meta={k: rec.get(k) for k in ("generator", "leak_flags", "visual_bbox")},
        )
    return variants


BUDGET_EXHAUSTED_TOKENS = 12000


def budget_exhausted_ids(threshold: int = BUDGET_EXHAUSTED_TOKENS, predictions: Optional[Path] = None) -> List[str]:
    """Items whose reasoning hit the 12k thinking budget (completion_tokens >= threshold) in the baseline
    run, or in ``predictions`` (e.g. a same-hardware C0 run) when given."""
    preds = load_predictions(predictions or paths.BASELINE_THINKING_PREDICTIONS)
    return [sid for sid, r in preds.items() if int(float(r.get("completion_tokens") or 0)) >= threshold]


# ---------------------------------------------------------------------------
# Diagnostic sets
# ---------------------------------------------------------------------------
SET_FIELDS = ["sample_id", "set", "subject", "visual_type", "question_type", "baseline_correct", "stratum", "inclusion_prob"]


def _largest_remainder(weights: Dict[str, float], total: int, caps: Dict[str, int]) -> Dict[str, int]:
    """Allocate ``total`` units proportionally to weights, never exceeding caps."""
    alloc = {k: 0 for k in weights}
    remaining = total
    active = {k for k in weights if caps[k] > 0}
    while remaining > 0 and active:
        wsum = sum(weights[k] for k in active)
        quotas = {k: remaining * weights[k] / wsum for k in active}
        floors = {k: min(int(math.floor(q)), caps[k] - alloc[k]) for k, q in quotas.items()}
        given = sum(floors.values())
        for k, v in floors.items():
            alloc[k] += v
        remaining -= given
        if remaining > 0:
            order = sorted(active, key=lambda k: (quotas[k] - math.floor(quotas[k])), reverse=True)
            for k in order:
                if remaining == 0:
                    break
                if alloc[k] < caps[k]:
                    alloc[k] += 1
                    remaining -= 1
        active = {k for k in active if alloc[k] < caps[k]}
        if given == 0 and remaining > 0 and all(alloc[k] >= caps[k] for k in weights):
            break
    return alloc


def build_set_h() -> List[Dict[str, Any]]:
    """Set H: the 210 random_subset items (human variants available), all outcomes."""
    baseline = load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    tags = json.loads(paths.VISUAL_TAGS_CACHE.read_text(encoding="utf-8"))
    rows = []
    for r in read_rows("random_subset_vqa", columns=["ID", "subject"]):
        sid = r["ID"]
        tag = tags.get(sid, {})
        rows.append({
            "sample_id": sid,
            "set": "H",
            "subject": r["subject"],
            "visual_type": tag.get("visual_type", ""),  # tags exist only for baseline failures
            "question_type": tag.get("question_type", ""),
            "baseline_correct": is_correct(baseline[sid]),
            "stratum": r["subject"],
            "inclusion_prob": "",  # H is VMMU's own random subset; weighting handled separately
        })
    return rows


def build_set_f(n: int = 200, seed: int = 3407, iq_floor: int = 40, exclude: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Set F: stratified sample of baseline failures outside H.

    Allocation: IQTest gets at least ``iq_floor`` (absent from H); the rest is proportional to
    each domain's remaining failures; within a domain, proportional to visual_type counts.
    ``inclusion_prob`` = sampled / available in the (domain, visual_type) stratum.
    """
    excluded = set(exclude)
    pool = [r for r in load_jsonl(paths.FAILURE_UNIVERSE) if r["sample_id"] not in excluded]
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pool:
        by_domain[r["domain"]].append(r)

    caps = {d: len(v) for d, v in by_domain.items()}
    iq = min(iq_floor, caps.get("IQTest", 0))
    rest_caps = {d: c for d, c in caps.items() if d != "IQTest"}
    domain_alloc = _largest_remainder({d: float(c) for d, c in rest_caps.items()}, n - iq, rest_caps)
    domain_alloc["IQTest"] = iq

    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for domain in sorted(by_domain):
        members = sorted(by_domain[domain], key=lambda r: r["sample_id"])
        by_vt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in members:
            by_vt[r.get("visual_type") or "unknown"].append(r)
        vt_caps = {vt: len(v) for vt, v in by_vt.items()}
        vt_alloc = _largest_remainder({vt: float(c) for vt, c in vt_caps.items()}, domain_alloc.get(domain, 0), vt_caps)
        for vt in sorted(by_vt):
            k = vt_alloc[vt]
            chosen = rng.sample(by_vt[vt], k) if k else []
            for r in chosen:
                rows.append({
                    "sample_id": r["sample_id"],
                    "set": "F",
                    "subject": domain,
                    "visual_type": vt,
                    "question_type": r.get("question_type", ""),
                    "baseline_correct": False,
                    "stratum": f"{domain}|{vt}",
                    "inclusion_prob": round(k / len(by_vt[vt]), 6),
                })
    if len(rows) != n:
        raise RuntimeError(f"Set F has {len(rows)} rows, expected {n}")
    return rows


def build_set_t(n: int = 200, seed: int = 3407, exclude: Iterable[str] = (), drop_ids: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Set T: held-out test sample for ViEGA (natural outcome mix, i.e. correct AND wrong items).

    Simple random sample within each subject, allocated proportionally to the subject sizes of the
    remaining pool (all VMMU items minus ``exclude`` = H and F, minus ``drop_ids`` = human-confirmed GT
    errors). Never used to write or tune routing rules; the frozen ViEGA policy is evaluated on it once.
    """
    excluded, dropped = set(exclude), set(drop_ids)
    baseline = load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    by_subject: Dict[str, List[str]] = defaultdict(list)
    for r in read_rows("full_vqa", columns=["ID", "subject"]):
        if r["ID"] not in excluded and r["ID"] not in dropped:
            by_subject[r["subject"]].append(r["ID"])
    caps = {s: len(v) for s, v in by_subject.items()}
    alloc = _largest_remainder({s: float(c) for s, c in caps.items()}, n, caps)
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for subject in sorted(by_subject):
        k = alloc[subject]
        for sid in sorted(rng.sample(sorted(by_subject[subject]), k)):
            rows.append({
                "sample_id": sid, "set": "T", "subject": subject, "visual_type": "", "question_type": "",
                "baseline_correct": is_correct(baseline[sid]), "stratum": subject,
                "inclusion_prob": round(k / caps[subject], 6),
            })
    if len(rows) != n:
        raise RuntimeError(f"Set T has {len(rows)} rows, expected {n}")
    return rows


def write_set(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_set(name: str) -> List[Dict[str, Any]]:
    with open(paths.SETS_DIR / f"{name}.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["baseline_correct"] = as_bool(r["baseline_correct"])
    return rows


def summarize_set(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n": len(rows),
        "baseline_correct": sum(r["baseline_correct"] for r in rows),
        "by_subject": dict(Counter(r["subject"] for r in rows)),
        "by_visual_type": dict(Counter(r["visual_type"] or "untagged" for r in rows)),
    }
