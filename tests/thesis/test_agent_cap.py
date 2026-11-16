"""The agent's budgets follow the token cap its memory was generated with (no hand-set threshold)."""
import numpy as np

from src.thesis import agent


def _memory(cap, n=400, seed=0):
    rng = np.random.default_rng(seed)
    T = np.minimum(rng.integers(200, int(cap * 1.3), n), cap)
    q = (T < cap * 0.9) & (rng.random(n) < 0.7)
    return agent.Memory([f"s{i}" for i in range(n)], T, q, rng.random(n) < 0.85, rng.uniform(0.02, 0.98, n),
                        rng.uniform(0.02, 0.98, n), cap=cap)


def test_default_cap_reproduces_frozen_grid():
    assert agent.GRID == tuple(range(0, 13000, 1000)) and agent.LOOP_TOKENS == 11900
    assert agent.Planner(_memory(12000), 4000, 8000).grid == agent.GRID


def test_grid_and_loop_label_follow_the_cap(tmp_path):
    mem = _memory(30000)
    pl = agent.Planner(mem, 4000, 8000)
    assert pl.grid[0] == 0 and pl.grid[-1] == 30000 and len(pl.grid) == 13
    assert agent.loop_tokens(30000) == 29900
    assert 0 <= pl.plan(agent.Percept("x", 0.5, 0.5)).budget <= 30000
    mem.save(tmp_path / "m.npz")
    assert agent.Memory.load(tmp_path / "m.npz").cap == 30000
