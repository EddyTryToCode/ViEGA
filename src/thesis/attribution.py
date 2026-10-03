"""Pre-registered attribution rules: condition outcomes -> failure family (see docs/analysis_plan_prereg.md).

Outcome keys: C0 (original baseline), C0p (re-run, retry control), C1..C5. Values: True/False/None (not run).
Rules are evaluated only for baseline failures (C0 is False); order encodes the earliest
bottleneck along integration -> visual evidence -> reasoning/knowledge.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

FAMILIES = [
    "UNSTABLE",
    "INTEGRATION",
    "VISUAL_EVIDENCE",
    "REASONING_CAPACITY",
    "KNOWLEDGE_OR_ITEM",
    "REASONING_OR_KNOWLEDGE",  # C3 wrong but C5 not run
    "INCOMPLETE",
]

# Family -> intervention predicted to help (H2). Families absent here have no matched intervention.
MATCHED_INTERVENTION = {
    "INTEGRATION": "I3",
    "VISUAL_EVIDENCE": "I4",
    "REASONING_CAPACITY": "I5",
}
# Secondary match used in a pre-registered sensitivity analysis (P2 as in-model reasoning aid).
SECONDARY_MATCH = {"REASONING_CAPACITY": "I2", "REASONING_OR_KNOWLEDGE": "I2"}

Outcomes = Dict[str, Optional[bool]]


def attribute(o: Outcomes) -> Tuple[str, List[str]]:
    """Return (family, flags) for one baseline failure."""
    o = {k: (None if v is None else bool(v)) for k, v in o.items()}  # accept numpy/pandas booleans
    if o.get("C0") is True:
        raise ValueError("attribute() is defined for baseline failures only (C0 must be False)")
    flags: List[str] = []
    if o.get("C4") is True:
        flags.append("PRIOR_SOLVABLE")
    if o.get("C1") is True and o.get("C2") is False:
        flags.append("NONMONOTONIC_DESCRIPTION")
    if o.get("C2") is True and o.get("C1") is True and o.get("C3") is False:
        flags.append("IMAGE_NEEDED_BEYOND_DESCRIPTION")

    if o.get("C0p") is None:
        return "INCOMPLETE", flags
    if o["C0p"] is True:
        return "UNSTABLE", flags
    if o.get("C1") is None:
        return "INCOMPLETE", flags
    if o["C1"] is True:
        return "INTEGRATION", flags
    if o.get("C2") is None and o.get("C3") is None:
        return "INCOMPLETE", flags
    if o.get("C2") is True or o.get("C3") is True:
        return "VISUAL_EVIDENCE", flags
    if o.get("C3") is None:
        return "INCOMPLETE", flags
    if o.get("C5") is None:
        return "REASONING_OR_KNOWLEDGE", flags
    return ("REASONING_CAPACITY" if o["C5"] else "KNOWLEDGE_OR_ITEM"), flags


def is_matched(family: str, intervention: str, secondary: bool = False) -> Optional[bool]:
    """True if the intervention targets the family; None when the family has no matched intervention."""
    table = {**MATCHED_INTERVENTION, **(SECONDARY_MATCH if secondary else {})}
    if family not in table:
        return None
    return table[family] == intervention
