"""Tests of G2.11f (stage B, phase 2; no table built): the rule at its edges, the
measure τ on a small case, the check of the tables of draw 2, and the whole script
with a "draw 2" that is draw 1 (τ = 1, x_2 - x_1 = 0).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_g2_11f.py
-q -p no:cacheprovider --basetemp=...``
"""

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_11f as G  # noqa: E402


def test_rule_edges():
    assert G.rule(0.5, 0.64)
    assert not G.rule(0.5 + 1e-12, 0.1)
    assert not G.rule(0.1, 0.64 + 1e-12)
    assert G.rule(-0.2, 0.0)


def test_measure_on_a_small_case():
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
    basis = Q.T                                     # orthonormal rows
    n = 4
    X1 = rng.normal(size=(6, 30))
    R1 = X1 - (X1 @ basis[:n].T) @ basis[:n]
    a = np.array([1.0, 0.5, 0.0, -0.3, 0.9, 0.2])
    W = rng.normal(size=(6, 30)) @ basis[n:].T @ basis[n:]        # outside P_n
    W -= (np.einsum("ij,ij->i", W, R1) / np.einsum("ij,ij->i", R1, R1))[:, None] * R1
    X2 = a[:, None] * R1 + 0.7 * W + (X1 @ basis[:n].T) @ basis[:n] * 2.0
    m = G.measure(X1, X2, basis, n)
    assert np.allclose(m["tau"], a, atol=1e-12)
    d11 = np.einsum("ij,ij->i", R1, R1)
    assert m["tau_pooled"] == pytest.approx((a * d11).sum() / d11.sum(), abs=1e-12)
    same = G.measure(X1, X1.copy(), basis, n)
    assert np.allclose(same["tau"], 1.0) and same["tau_pooled"] == pytest.approx(1)
    assert np.all(same["rms_x2_x1"] == 0) and np.allclose(same["cos"], 1.0)


def fake_table(d, x, y, seed):
    import boundary as B

    os.makedirs(d, exist_ok=True)
    np.savez(B.table_path(str(d), (x, y), 0.0), seed=np.asarray(seed))


def test_check_tables(tmp_path):
    nodes = [(0.0, 0.0), (5.0, -2.5), (-5.0, 2.5)]
    d2 = tmp_path / "d2"
    fake_table(d2, 0.0, 0.0, G.SEED_D2)
    fake_table(d2, 5.0, -2.5, 20261123)
    bad = G.check_tables(nodes, str(d2), G.SEED_D2)
    assert len(bad) == 2 and "seed 20261123" in bad[0] and "missing" in bad[1]
    fake_table(d2, -5.0, 2.5, G.SEED_D2)
    np.savez(__import__("boundary").table_path(str(d2), (5.0, -2.5), 0.0),
             seed=np.asarray(G.SEED_D2))
    assert G.check_tables(nodes, str(d2), G.SEED_D2) == []


def test_refusals(tmp_path):
    out = tmp_path / "out"
    args = ["--root", str(tmp_path / "draws"), "--outdir", str(out), "--dry"]
    assert G.main(args) == 2                         # draw 2 absent
    os.makedirs(out)
    (out / "G2.11f.md").write_text("x")
    assert G.main(args) == 2                         # written once


def test_quote():
    if not os.path.exists(G.COPY):
        pytest.skip("copy not available")
    t = G.gate_text()
    assert t.startswith("**G2.11f.") and "What follows a go" not in t


@pytest.mark.skipif(not os.path.exists(G.BASIS), reason="no registered basis")
def test_draw2_equal_to_draw1(tmp_path, monkeypatch):
    """A draw 2 made of links to the registered tables: τ = 1, x_2 - x_1 = 0, and the
    controls hold (A and B of G2.11e, and draw 1 afresh)."""
    import boundary as B
    import family_b as FB

    d2 = tmp_path / "draws" / "d2"
    os.makedirs(d2)
    grid = FB.grid_a()
    for p in range(grid.n):
        src = FB.table_of(float(grid.x[p]), float(grid.y[p]))
        if src is not None:
            os.symlink(src, B.table_path(str(d2), (grid.x[p], grid.y[p]), 0.0))
    monkeypatch.setattr(G, "SEED_D2", FB.SEED_REGISTERED)
    monkeypatch.setattr(FB, "draw_seed", lambda k: FB.SEED_REGISTERED)
    out = tmp_path / "out"
    args = ["--root", str(tmp_path / "draws"), "--outdir", str(out),
            "--members", "113,74,0,200", "--jobs", "2"]
    assert G.main(args + ["--dry"]) == 0 and not os.path.exists(out)
    assert G.main(args) == 10                        # τ = 1 > 0.5: no go
    r = json.load(open(out / "G2.11f.json"))
    assert r["control_fresh_draw1_max_abs"] == 0.0
    for n in ("26", "51"):
        pm = r["ranks"][n]["per_member"]
        assert np.allclose(pm["tau"], 1.0, atol=1e-12)
        assert max(pm["rms_x2_x1"]) == 0.0
        assert r["ranks"][n]["tau_pooled"] == pytest.approx(1.0, abs=1e-12)
    assert max(c["rel"] for c in r["control_registered"].values()) < 1e-9
    assert not r["rule"]["go"] and r["exit_code"] == 10
    assert G.main(args) == 2
