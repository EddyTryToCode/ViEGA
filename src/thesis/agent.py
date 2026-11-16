"""ViEGA agent, final version (docs/agent_live_prereg.md): a utility-based agent that judges its own reliability and decides,
question by question, how long the open model may think and when to call the external tool.

Loop for one question
  1. Perceive and self-assess BEFORE thinking: one prefill pass over page image + question; two linear probes on the hidden
     state of the last prompt token give r_loop = P(the trace will not converge) and r_wrong = P(the answer will be wrong).
  2. Plan: recall the k past graded episodes whose self-assessment is closest (episodic memory) and estimate, for every
     action, the expected utility  V * P(correct) - thinking tokens - R * [external call]:
        "ask Gemini now"  or  "think with budget b", b in GRID (unfinished at b -> Gemini; finished -> step 4).
     The best action becomes the plan, which also carries the agent's forecast of its own accuracy, tokens and calls.
  3. Act and monitor: Qwen thinks (streamed); the run stops at b tokens.
  4. Self-check AFTER answering: P(correct | tokens used, r_loop, r_wrong) from a logistic model fitted on memory; keep the
     answer if V * P(correct) >= V * P(Gemini correct | neighbours) - R, otherwise call Gemini.
V (value of one correct answer) and R (cost of one external call), both in thinking tokens, are the operator's prices;
there is no hand-set token threshold or routing share.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

BUDGET_CAP = 12000   # token cap the memory traces were generated with (Qwen3-VL-8B runs); not a tuned threshold
LOOP_MARGIN = 100    # a trace within this many tokens of the cap counts as "did not converge"
STATE_LAYERS = (6, 12, 16, 20, 24, 28, 32, 36)   # layers stored by scripts/extract_states.py (index into H)


def budget_grid(cap: int = BUDGET_CAP, steps: int = 12) -> tuple:
    """Budgets the planner may choose: 0 (ask Gemini before thinking) and `steps` equal steps up to the cap."""
    return tuple(round(cap * i / steps) for i in range(steps + 1))


def loop_tokens(cap: int = BUDGET_CAP) -> int:
    return cap - LOOP_MARGIN


GRID = budget_grid()                  # (0, 1000, ..., 12000)
LOOP_TOKENS = loop_tokens()           # 11900


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class LinearProbe:
    """StandardScaler + LogisticRegression folded into one linear map on one stored layer."""
    layer_idx: int
    w: np.ndarray
    b: float

    @classmethod
    def from_pipeline(cls, pipe, layer_idx: int) -> "LinearProbe":
        sc, lr = pipe[0], pipe[-1]
        w = lr.coef_[0] / sc.scale_
        return cls(layer_idx, w.astype(np.float64), float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum()))

    def __call__(self, H: np.ndarray) -> float:
        """H: [layers, d] states of the last prompt token (one checkpoint)."""
        return float(1 / (1 + np.exp(-(np.asarray(H[self.layer_idx], np.float64) @ self.w + self.b))))


@dataclass
class SensorCalibration:
    """Maps a probe score read from another runtime (4-bit NF4) onto the scale of the fp16 states the memory was built
    from, by matching mean and SD of the logits on questions read by both (states only, no labels)."""
    mu_src: float
    sd_src: float
    mu_ref: float
    sd_ref: float

    def __call__(self, p: float) -> float:
        z = self.mu_ref + self.sd_ref / self.sd_src * (float(logit(p)) - self.mu_src)
        return float(1 / (1 + np.exp(-z)))


@dataclass
class Percept:
    sid: str
    r_loop: float
    r_wrong: float
    ms: float = 0.0


class Memory:
    """Graded past episodes: self-assessment before thinking, trace length, Qwen correct, Gemini correct.
    `cap` is the token cap the traces were generated with; the planner's budgets and the "did not converge" label follow it,
    so a new model only needs its memory traces generated with its own cap (no threshold to set by hand)."""

    def __init__(self, sid, T, q, g, r_loop, r_wrong, source=None, cap: int = BUDGET_CAP):
        self.cap = int(cap)
        self.sid = np.asarray(sid, dtype=object)
        self.T, self.q, self.g = (np.asarray(x, float) for x in (T, q, g))
        self.r_loop, self.r_wrong = np.asarray(r_loop, float), np.asarray(r_wrong, float)
        self.source = np.asarray(source if source is not None else [""] * len(self.sid), dtype=object)
        L = np.c_[logit(self.r_loop), logit(self.r_wrong)]
        self.mu, self.sd = L.mean(0), L.std(0)
        self.z = (L - self.mu) / self.sd

    def __len__(self) -> int:
        return len(self.sid)

    def coords(self, r_loop: float, r_wrong: float) -> np.ndarray:
        return (np.array([logit(r_loop), logit(r_wrong)]) - self.mu) / self.sd

    def neighbours(self, r_loop: float, r_wrong: float, k: int, exclude: Optional[str] = None) -> np.ndarray:
        d = ((self.z - self.coords(r_loop, r_wrong)) ** 2).sum(1)
        if exclude is not None:
            d = np.where(self.sid == exclude, np.inf, d)
        return np.argpartition(d, k)[:k]

    def percentile(self, r_loop: float, r_wrong: float) -> tuple:
        return float((self.r_loop < r_loop).mean()), float((self.r_wrong < r_wrong).mean())

    def save(self, path: Path) -> None:
        np.savez(path, sid=self.sid.astype(str), T=self.T, q=self.q, g=self.g, r_loop=self.r_loop, r_wrong=self.r_wrong,
                 source=self.source.astype(str), cap=self.cap)

    @classmethod
    def load(cls, path: Path) -> "Memory":
        z = np.load(path, allow_pickle=False)
        cap = int(z["cap"]) if "cap" in z.files else BUDGET_CAP   # memories saved before the cap was stored: 12,000
        return cls(z["sid"], z["T"], z["q"], z["g"], z["r_loop"], z["r_wrong"], z["source"], cap=cap)


class PostCheck:
    """P(Qwen answer correct | it finished after T tokens, r_loop, r_wrong), fitted on finished memory episodes."""

    def __init__(self, memory: Memory):
        fin = memory.T < loop_tokens(memory.cap)
        self.m = LogisticRegression(max_iter=2000).fit(self._x(memory.T, memory.r_loop, memory.r_wrong)[fin], memory.q[fin])

    @staticmethod
    def _x(T, r_loop, r_wrong):
        return np.c_[np.log1p(np.asarray(T, float)), logit(r_loop), logit(r_wrong)]

    def p(self, T, r_loop, r_wrong) -> np.ndarray:
        return self.m.predict_proba(self._x(np.atleast_1d(T), np.broadcast_to(r_loop, np.shape(np.atleast_1d(T))),
                                            np.broadcast_to(r_wrong, np.shape(np.atleast_1d(T)))))[:, 1]


@dataclass
class Plan:
    budget: int                      # 0 = ask Gemini before thinking
    eu: Dict[int, float]             # expected utility of every action (tokens)
    p_gemini: float                  # P(Gemini correct) among the neighbours
    keep_threshold: float            # keep a finished answer if P(correct) >= this
    forecast: Dict[str, float]       # agent's own expectation for the chosen action: acc, tokens, call
    diagnosis: str                   # self-diagnosis: which risk dominates and its percentile in memory


class Planner:
    def __init__(self, memory: Memory, V: float, R: float, k: int = 200, grid: Optional[Sequence[int]] = None):
        grid = budget_grid(memory.cap) if grid is None else grid
        self.mem, self.V, self.R, self.k, self.grid = memory, float(V), float(R), int(k), tuple(grid)
        self.post = PostCheck(memory)
        self.qhat = self.post.p(memory.T, memory.r_loop, memory.r_wrong)

    def plan(self, p: Percept, exclude: Optional[str] = None) -> Plan:
        m, V, R = self.mem, self.V, self.R
        nb = m.neighbours(p.r_loop, p.r_wrong, self.k, exclude)
        T, q, g = m.T[nb], m.q[nb], m.g[nb]
        pg = float(g.mean()); thr = pg - R / V
        keep = self.qhat[nb] >= thr
        fin_val = np.where(keep, V * q, V * g - R) - T
        eu = {0: V * pg - R}
        for b in self.grid[1:]:
            eu[b] = float(np.mean(np.where(T <= b, fin_val, V * g - R - b)))
        b = max(eu, key=lambda x: (eu[x], -x))
        if b == 0:
            fc = {"acc": pg, "tokens": 0.0, "call": 1.0}
        else:
            fin = T <= b
            fc = {"acc": float(np.mean(np.where(fin & keep, q, g))), "tokens": float(np.mean(np.minimum(T, b))),
                  "call": float(np.mean(~(fin & keep)))}
        pl, pw = m.percentile(p.r_loop, p.r_wrong)
        diag = "rủi ro thấp" if max(pl, pw) < 0.5 else ("có thể không hội tụ" if pl >= pw else "có thể sai")
        return Plan(int(b), eu, pg, float(thr), fc, f"{diag} (phân vị {100 * max(pl, pw):.0f})")

    def keep(self, plan: Plan, p: Percept, tokens: float) -> tuple:
        qh = float(self.post.p(tokens, p.r_loop, p.r_wrong)[0])
        return qh >= plan.keep_threshold, qh


def replay(planner: Planner, sid, r_loop, r_wrong, T, q, g, exclude_self: bool = True) -> Dict[str, np.ndarray]:
    """Exact simulation of the agent on recorded traces (a trace that ends after b tokens is cut at b)."""
    n = len(sid); out = {k: np.zeros(n) for k in ("budget", "call", "used", "correct", "f_acc", "f_tok", "f_call")}
    for i in range(n):
        p = Percept(sid[i], r_loop[i], r_wrong[i])
        pl = planner.plan(p, sid[i] if exclude_self else None)
        b = pl.budget
        if b == 0:
            call, used = True, 0.0
        elif T[i] <= b:
            call, used = not planner.keep(pl, p, T[i])[0], T[i]
        else:
            call, used = True, float(b)
        out["budget"][i], out["call"][i], out["used"][i] = b, call, used
        out["correct"][i] = g[i] if call else q[i]
        out["f_acc"][i], out["f_tok"][i], out["f_call"][i] = pl.forecast["acc"], pl.forecast["tokens"], pl.forecast["call"]
    return out


def calibrate(memory: Memory, target_call: float = 0.25, Vs=(4000, 8000, 16000, 32000, 64000),
              Rs=(2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000), k: int = 200, fallback: bool = False) -> Dict[str, Any]:
    """Pick the prices from memory alone (leave-one-out): among (V, R) whose memory call rate is within 2 points of the
    target, keep those at least as accurate as the token cap with the same number of calls, and take the fewest tokens.
    fallback (second live run only): if no pair passes, widen to 4 points with accuracy >= cap - 0.005 (fewest tokens),
    else take the pair within 4 points with the best accuracy margin over the cap."""
    m = memory; rows = []
    for V in Vs:
        for R in Rs:
            r = replay(Planner(m, V, R, k), m.sid, m.r_loop, m.r_wrong, m.T, m.q, m.g, exclude_self=True)
            calls = int(r["call"].sum())
            X = np.sort(m.T)[::-1][calls] if calls < len(m) else 0.0
            cap_acc = float(np.where(m.T > X, m.g, m.q).mean())
            rows.append({"V": V, "R": R, "call": calls / len(m), "acc": float(r["correct"].mean()),
                         "tokens": float(r["used"].sum() / m.T.sum()), "cap_acc": cap_acc,
                         "cap_tokens": float(np.minimum(m.T, X).sum() / m.T.sum())})
    ok = [r for r in rows if abs(r["call"] - target_call) <= 0.02 and r["acc"] >= r["cap_acc"]]
    best = min(ok, key=lambda r: r["tokens"]) if ok else None
    out = {"best": best, "rows": rows, "target_call": target_call, "k": k, "stage": 1 if ok else None}
    if best is None and fallback:   # docs/agent_live2_prereg.md: written before any run of the second live test
        near = [r for r in rows if abs(r["call"] - target_call) <= 0.04]
        ok2 = [r for r in near if r["acc"] >= r["cap_acc"] - 0.005]
        if ok2:
            out.update(best=min(ok2, key=lambda r: r["tokens"]), stage=2)
        elif near:
            out.update(best=max(near, key=lambda r: (r["acc"] - r["cap_acc"], -r["tokens"])), stage=3)
    return out


# ----------------------------------------------------------------------------------------------- the acting agent

@dataclass
class ThinkResult:
    answer: Optional[str]
    tokens: int
    finished: bool
    seconds: float
    record: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    answer: Optional[str]
    seconds: float


class Tools(Protocol):
    async def sense(self, sid: str) -> Percept: ...
    async def think(self, sid: str, max_tokens: int, on_progress: Callable[[int], None]) -> ThinkResult: ...
    async def ask_gemini(self, sid: str) -> ToolResult: ...


@dataclass
class Episode:
    sid: str
    answer: Optional[str] = None
    source: str = ""                 # "qwen" or "gemini"
    tokens: int = 0
    called: bool = False
    budget: int = -1
    percept: Dict[str, float] = field(default_factory=dict)
    plan: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0

    def log(self, t0: float, kind: str, **detail) -> None:
        self.steps.append({"t": round(time.perf_counter() - t0, 3), "kind": kind, **detail})


class ViEGAAgent:
    def __init__(self, planner: Planner, tools: Tools, exclude_self: bool = False, progress_every: int = 1000):
        self.planner, self.tools, self.exclude_self, self.every = planner, tools, exclude_self, progress_every

    async def solve(self, sid: str) -> Episode:
        t0 = time.perf_counter(); ep = Episode(sid)
        p = await self.tools.sense(sid)
        ep.percept = asdict(p)
        ep.log(t0, "tự đánh giá trước khi nghĩ", r_loop=round(p.r_loop, 4), r_wrong=round(p.r_wrong, 4), sensor_ms=round(p.ms, 1))
        pl = self.planner.plan(p, sid if self.exclude_self else None)
        ep.budget = pl.budget
        ep.plan = {"budget": pl.budget, "eu": {str(k): round(v, 1) for k, v in pl.eu.items()}, "p_gemini": round(pl.p_gemini, 4),
                   "keep_threshold": round(pl.keep_threshold, 4), "forecast": {k: round(v, 4) for k, v in pl.forecast.items()},
                   "diagnosis": pl.diagnosis}
        ep.log(t0, "lập kế hoạch", budget=pl.budget, diagnosis=pl.diagnosis, forecast=ep.plan["forecast"])
        if pl.budget > 0:
            marks = []
            res = await self.tools.think(sid, pl.budget, lambda n: marks.append(n) if n % self.every == 0 else None)
            ep.tokens = res.tokens
            ep.log(t0, "suy nghĩ", max_tokens=pl.budget, tokens=res.tokens, finished=res.finished, answer=res.answer,
                   seconds=round(res.seconds, 2), progress=marks)
            if res.finished and res.answer is not None:
                keep, qh = self.planner.keep(pl, p, res.tokens)
                ep.log(t0, "tự kiểm sau khi trả lời", p_correct=round(qh, 4), keep=keep)
                if keep:
                    ep.answer, ep.source = res.answer, "qwen"
        if ep.source != "qwen":
            g = await self.tools.ask_gemini(sid)
            ep.called, ep.answer, ep.source = True, g.answer, "gemini"
            ep.log(t0, "gọi công cụ Gemini", answer=g.answer, seconds=round(g.seconds, 2))
        ep.seconds = round(time.perf_counter() - t0, 3)
        return ep


def save_agent(path: Path, probes: Dict[str, LinearProbe], memory: Memory, prices: Dict[str, Any], meta: Dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, pr in probes.items():
        np.savez(path / f"probe_{name}.npz", layer_idx=pr.layer_idx, w=pr.w, b=pr.b)
    memory.save(path / "memory.npz")
    (path / "agent.json").write_text(json.dumps({"prices": prices, **meta}, ensure_ascii=False, indent=1), encoding="utf-8")


def load_agent(path: Path) -> tuple:
    probes = {}
    for f in sorted(path.glob("probe_*.npz")):
        z = np.load(f)
        probes[f.stem[6:]] = LinearProbe(int(z["layer_idx"]), z["w"], float(z["b"]))
    cfg = json.loads((path / "agent.json").read_text(encoding="utf-8"))
    mem = Memory.load(path / "memory.npz")
    pr = cfg["prices"]
    return probes, Planner(mem, pr["V"], pr["R"], pr.get("k", 200), cfg.get("grid")), cfg
