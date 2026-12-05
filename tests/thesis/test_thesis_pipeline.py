"""Offline tests for src/thesis (no network: the mock backend is selected explicitly)."""
import asyncio
import io

import pandas as pd
import pytest
from PIL import Image

from src.thesis import attribution, data, paths, prompts, routing, runner, stats
from src.thesis.client import ChatClient, CostTracker, load_model_specs


@pytest.fixture(scope="module")
def human_variants():
    try:
        return data.load_human_variants(with_images=False)
    except FileNotFoundError as e:  # fresh clone without the VMMU parquet shards in data/data/
        pytest.skip(f"VMMU data not downloaded: {e}")


@pytest.fixture(scope="module")
def h_items(human_variants):
    try:
        return data.load_items(list(human_variants), with_images=False)
    except FileNotFoundError as e:
        pytest.skip(f"VMMU data not downloaded: {e}")


def test_human_variants_reproduce_vmmu_prompts(human_variants, h_items):
    """C1 templates reproduce VMMU's prompts byte-for-byte; C2 up to whitespace
    (11/210 VMMU description prompts carry an extra blank line before the instruction)."""
    import re

    def norm(s):
        return re.sub(r"\s+", " ", s).strip()

    cropped = {r["ID"]: r["vn_prompt"] for r in data.read_rows("cropped_random_subset_vqa", columns=["ID", "vn_prompt"])}
    described = {r["ID"]: r["vn_prompt"] for r in data.read_rows("cropped_random_subset_vqa_description", columns=["ID", "vn_prompt"])}
    assert len(human_variants) == 210
    for sid, v in human_variants.items():
        v.crop_image = b"x"  # placeholder; only text is compared
        item = h_items[sid]
        assert prompts.build_condition("C1", item, v).text == cropped[sid].strip()
        assert norm(prompts.build_condition("C2", item, v).text) == norm(described[sid])


def test_answer_instruction_formats(h_items):
    instr = {i.instruction for i in h_items.values()}
    assert any("{Z}" in s for s in instr) and any("{9}" in s for s in instr) and any("{Y, Z}" in s for s in instr)
    assert all(not s.startswith("Trả lời") for s in instr)


def test_text_conditions_have_no_image_and_no_id(human_variants, h_items):
    sid = next(iter(human_variants))
    for cond in ("C3", "C4"):
        p = prompts.build_condition(cond, h_items[sid], human_variants[sid])
        assert p.images == []
        assert "_key_" not in p.text


def test_crop_image():
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buf, format="PNG")
    out = Image.open(io.BytesIO(data.crop_image(buf.getvalue(), [250, 0, 750, 1000], pad=0)))
    assert out.size == (100, 100)


@pytest.mark.parametrize(
    "o,family",
    [
        ({"C0": False, "C0p": True}, "UNSTABLE"),
        ({"C0": False, "C0p": False, "C1": True}, "INTEGRATION"),
        ({"C0": False, "C0p": False, "C1": False, "C2": False, "C3": True}, "VISUAL_EVIDENCE"),
        ({"C0": False, "C0p": False, "C1": False, "C2": False, "C3": False, "C5": True}, "REASONING_CAPACITY"),
        ({"C0": False, "C0p": False, "C1": False, "C2": False, "C3": False, "C5": False}, "KNOWLEDGE_OR_ITEM"),
        ({"C0": False, "C0p": False, "C1": False, "C2": False, "C3": False}, "REASONING_OR_KNOWLEDGE"),
        ({"C0": False}, "INCOMPLETE"),
    ],
)
def test_attribution_rules(o, family):
    assert attribution.attribute(o)[0] == family


def test_attribution_flags():
    fam, flags = attribution.attribute({"C0": False, "C0p": False, "C1": True, "C2": False, "C4": True})
    assert fam == "INTEGRATION" and "PRIOR_SOLVABLE" in flags and "NONMONOTONIC_DESCRIPTION" in flags


def test_stats():
    lo, hi = stats.clopper_pearson(15, 50)
    assert abs(lo - 0.179) < 0.002 and abs(hi - 0.446) < 0.002  # matches the P2 pilot CI in the handoff
    m = stats.mcnemar_exact([0, 0, 0, 1, 1], [1, 1, 0, 1, 0])
    assert (m["b01"], m["b10"]) == (2, 1)
    boot = stats.cluster_bootstrap(list(range(50)), lambda idx: float(len(idx)), n_boot=50)
    assert boot["estimate"] == 50


def test_routing_oracle_and_uniform():
    rows = pd.DataFrame([
        {"sample_id": "a", "action": "keep", "correct": 0, "cost": 0}, {"sample_id": "a", "action": "I2", "correct": 1, "cost": 5},
        {"sample_id": "b", "action": "keep", "correct": 1, "cost": 0}, {"sample_id": "b", "action": "I2", "correct": 0, "cost": 5},
    ])
    correct, cost = routing.pivot_outcomes(rows)
    uni = routing.evaluate(routing.uniform_policy(correct, "I2"), correct, cost)
    ora = routing.evaluate(routing.oracle_policy(correct, cost), correct, cost)
    assert uni["accuracy"] == 0.5 and uni["harmed"] == 1
    assert ora["accuracy"] == 1.0 and ora["mean_extra_cost"] == 2.5


def test_parsers():
    assert runner.parse_bbox('```json\n{"bbox_2d": [1, 2, 3, 4]}\n```') == [1, 2, 3, 4]
    assert runner.parse_bbox("no box") is None
    assert runner.parse_ocr('{"Text": "abc", "Image description": "d"}') == {"text": "abc", "description": "d"}


def test_runner_end_to_end_with_mock(tmp_path, monkeypatch, human_variants):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    ids = sorted(human_variants)[:3]
    items = data.load_items(ids)
    variants = {k: v for k, v in data.load_human_variants().items() if k in ids}
    spec = load_model_specs()["mock"]

    async def go():
        client = ChatClient(spec, CostTracker(cap_usd=1.0))
        p1 = await runner.run_condition(client, "E1", "C1", items, variants, "human", ids, "H")
        await runner.run_condition(client, "E1", "C1", items, variants, "human", ids, "H")  # resume: no duplicates
        p3 = await runner.run_intervention(client, "E2", "I3", items, ids, tool_client=client, set_name="H")
        p4 = await runner.run_intervention(client, "E2", "I4", items, ids, tool_client=client, set_name="H")
        await client.aclose()
        return p1, p3, p4

    p1, p3, p4 = asyncio.run(go())
    recs = data.load_jsonl(p1)
    assert len(recs) == 3 and {r["condition"] for r in recs} == {"C1"}
    assert all("_key_" not in r["raw_output"] for r in recs)
    assert len(data.load_jsonl(p3)) == 3
    assert {r["condition"] for r in data.load_jsonl(p4)} == {"I4"}
    assert (p1.parent / "run_config.yaml").exists()


def test_i7_uses_original_prompt(h_items):
    item = next(iter(h_items.values()))
    assert prompts.build_intervention("I7", item).text == item.prompt


def test_normalize_base_urls():
    from src.thesis.client import normalize_base_urls

    assert normalize_base_urls("http://a:8080, http://b:8081/v1/", "llama_cpp") == "http://a:8080/v1,http://b:8081/v1"
    assert normalize_base_urls("https://openrouter.ai/api/v1", "openrouter") == "https://openrouter.ai/api/v1"


def test_variant_leak_flags_and_box():
    from src.thesis.variants_gen import leak_flags, to_xyxy

    assert leak_flags("Đồ thị có cực đại tại x = 0")["strong"] == []
    assert leak_flags("Vì vậy đáp án là B")["strong"]
    assert leak_flags("Bốn phương án A, B, C, D là các hình vuông")["strong"] == []  # IQ options are pictures
    assert leak_flags("Phương án C phù hợp với quy luật")["strong"]
    assert leak_flags("bốn hình tròn lựa chọn A, B, C, D ở bên phải")["strong"] == []
    assert leak_flags("tập xác định ℝ\\{0}")["strong"] == []
    assert leak_flags("Nên chọn C vì quy luật xoay")["strong"]
    assert to_xyxy([100, 200, 300, 400]) == [200.0, 100.0, 400.0, 300.0]
    assert to_xyxy(None) is None


def test_h2_contrast_synthetic():
    from src.thesis import analysis

    fams = pd.DataFrame({"family": ["INTEGRATION"] * 20 + ["VISUAL_EVIDENCE"] * 20}, index=[f"s{i}" for i in range(40)])
    rows = []
    for i, sid in enumerate(fams.index):
        fam = fams.family.iloc[i]
        for iv in ("I3", "I4"):
            matched = (fam == "INTEGRATION" and iv == "I3") or (fam == "VISUAL_EVIDENCE" and iv == "I4")
            rows.append({"sample_id": sid, "intervention": iv, "correct": matched and i % 2 == 0})
    res = analysis.h2_contrast(fams, pd.DataFrame(rows), candidates=["I3", "I4"], n_boot=200)
    assert res["recovery_matched"]["rate"] == 0.5 and res["recovery_mismatched"]["rate"] == 0.0
    assert res["h2_supported"]


def test_cost_tracker_ledger(tmp_path):
    from src.thesis.client import BudgetExceeded

    led = tmp_path / "spend.jsonl"
    t = CostTracker(cap_usd=1.0, ledger=led, budget="google")
    t.add(0.6, "m")
    t2 = CostTracker(cap_usd=1.0, ledger=led, budget="google")  # new process sees prior spend
    assert abs(t2.spent_usd - 0.6) < 1e-9
    t2.add(0.5, "m")
    with pytest.raises(BudgetExceeded):
        t2.check()
    assert CostTracker(cap_usd=1.0, ledger=led, budget="other").spent_usd == 0


def test_attribution_accepts_numpy_bools():
    import numpy as np

    fam, _ = attribution.attribute({"C0": np.bool_(False), "C0p": np.bool_(False), "C1": np.bool_(True)})
    assert fam == "INTEGRATION"
