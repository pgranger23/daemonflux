"""Tests of the toy of stage 2 (order T, T2; no solve): the forward-only limit, the
convergence in the grid step, the second order in the scale of a quadratic deficit,
the coupling of the azimuth orders, and the refusals of the gate script.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_stage2_toy.py -q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_15a as G  # noqa: E402
import stage2_toy as T  # noqa: E402

P = G.toy_params()


def test_forward_only_limit():
    t = T.Toy(forward_only=True, **P)
    b, db = T.boundary_linear(0.005)
    r = T.terms(t, 20.0, b, db, 0.1)
    ref = T.reference(t, 20.0, b, 0.1)
    s1 = r["stage1"]
    assert np.max(np.abs(ref - s1)) <= 1e-12 * np.abs(s1).max()   # stage 1 exact
    assert r["srcB_max"] <= 1e-15 * np.abs(s1).max()
    assert np.abs(r["B"]).max() <= 1e-15 * np.abs(s1).max()
    assert np.abs(r["note1"]).max() > 1e-2 * np.abs(s1).max()   # the first note fails


def test_A_cancels_to_second_order_in_the_step():
    """In the forward-only limit the two parts of (A) cancel only to the grid's
    O(dz^2): the reason the 1e-10 of (i) cannot be read on this toy."""
    t = T.Toy(forward_only=True, **P)
    b, db = T.boundary_linear(0.005)
    e = []
    for dz in (0.2, 0.1, 0.05, 0.025):
        r = T.terms(t, 20.0, b, db, dz)
        pa = max(np.abs(r["A_parts"][0]).max(), np.abs(r["A_parts"][1]).max())
        e.append(np.abs(r["A"]).max() / pa)
    assert all(3.5 <= e[k] / e[k + 1] <= 4.5 for k in range(3))
    q = G.part_i(P, 30.0)                      # the gate's item, as changed
    assert len(q["A_cancel_ratios"]) == 3
    assert all(3.5 <= x <= 4.5 for x in q["A_cancel_ratios"])


def test_linear_D_term_B_converges():
    t = T.Toy(**P)
    b, db = T.boundary_linear(0.005)
    out = []
    for dz in (0.2, 0.1):
        r = T.terms(t, 20.0, b, db, dz)
        ref = T.reference(t, 20.0, b, dz)
        e1 = ref - r["stage1"]
        sel = G.select(r["stage1"], e1)
        out.append(np.max(np.abs(ref - r["stage1"] - r["B"])[sel] / np.abs(e1[sel])))
        assert np.min(np.abs(ref - r["stage1"] - r["note1"])[sel]
                      / np.abs(e1[sel])) > 0.2
    assert 3.0 < out[0] / out[1] < 5.0


def test_quadratic_second_order():
    t = T.Toy(**P)
    res = {}
    for L in (100.0, 200.0):
        b, db = T.boundary_quadratic(1.0, L)
        r = T.terms(t, 30.0, b, db, 0.05)
        ref = T.reference(t, 30.0, b, 0.05)
        res[L] = (ref - r["stage1"] - r["B"], ref - r["stage1"], r["stage1"])
    sel = G.select(res[200.0][2], res[200.0][1])
    q = np.abs(res[100.0][0][sel]).max() / np.abs(res[200.0][0][sel]).max()
    assert 3.5 < q < 4.5


def test_azimuth_coupling():
    r = T.azimuth_coupling(m=2)
    for v in r.values():
        assert v["expected_err"] < 1e-14 and v["other_orders_max"] < 1e-14


def test_gate_script_refuses_and_quotes(tmp_path):
    if os.path.exists(G.COPY):
        t = G.gate_text()
        assert t.startswith("**G2.15(a1)") and "Order T" not in t
    if os.path.exists(G.COPY_CHANGE):
        c = G.change_text()
        assert c.startswith("**The change of (i)") and "The readings" not in c
    out = tmp_path / "o"
    os.makedirs(out)
    (out / "G2.15a.md").write_text("x")
    assert G.main(["--outdir", str(out)]) == 2
