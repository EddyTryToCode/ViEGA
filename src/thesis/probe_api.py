"""Training-free risk scoring for an exam-solving agent: a linear probe on the VLM's hidden state (VMMU, MMMU-Pro).

The VLM is never fine-tuned. A probe is one linear map on one hidden-state vector (4.096 floats), so scoring costs
about a microsecond on CPU; the only real cost is getting the vector:
  - ``do_truoc`` (position ``pre``, layer 28): one prefill pass over image + question, BEFORE any thinking token;
  - ``do_sau``   (position ``end``, layer 16): the state after the model has written its answer.
Vectors are read as in scripts/extract_states.py (HF bf16 model, forward hooks on the decoder layers).

Usage:
    probe = RiskProbe.load("do_truoc")          # results/thesis/viega/probe_export/do_truoc.npz
    r = probe.risk(h)                           # h: np.ndarray [4096] -> P(Qwen answer is wrong)
    action = probe.decide(r, route_above=0.62)  # "keep" | "route"
Probes are exported by scripts/probe_harness.py; their raw outputs are already well calibrated on held-out
MMMU-Pro (ECE about 0.04), so ``risk`` can be read as a probability.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.thesis import paths

EXPORT_DIR = paths.RESULTS_DIR / "viega" / "probe_export"


@dataclass
class RiskProbe:
    w: np.ndarray          # [d] weights folded with the standardizer
    b: float
    meta: Dict

    @classmethod
    def load(cls, name: str, directory: Optional[Path] = None) -> "RiskProbe":
        z = np.load((directory or EXPORT_DIR) / f"{name}.npz")
        w = (z["coef"] / z["scale"]).astype(np.float32)
        b = float(z["intercept"] - (z["coef"] * z["mean"] / z["scale"]).sum())
        return cls(w, b, json.loads(str(z["meta"])))

    @property
    def layer(self) -> int:
        return int(self.meta["layer"])

    @property
    def position(self) -> str:
        return str(self.meta["position"])

    def risk(self, h: np.ndarray) -> np.ndarray:
        """P(answer wrong) for one vector [d] or a batch [n, d]."""
        z = np.asarray(h, np.float32) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def decide(risk: float, route_above: float) -> str:
        """Harness gate: hand the item to the stronger model when the risk exceeds the threshold."""
        return "route" if risk > route_above else "keep"

    @staticmethod
    def threshold_for_budget(risks: np.ndarray, budget: float) -> float:
        """Threshold that routes the top ``budget`` share of a reference batch (e.g. a calibration set)."""
        return float(np.quantile(np.asarray(risks), 1.0 - budget))
