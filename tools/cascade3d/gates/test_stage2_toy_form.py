"""Tests of the toy behind G2.15(a3) (order Y, Y1; no solve): (A) against finite
differences, (B) against e1 for a linear deficit, the forward-only limit, test 8,
and the gate script on synthetic configurations with its refusal to overwrite.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_stage2_toy_form.py -q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_15a3 as G  # noqa: E402
import stage2_toy_form as TF  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402


def test_A_is_the_gradient_left_by_stage1():
    """g_A against finite differences of (true boundary - stage 1's reading)."""
    t = TF.FormToy()
    t.set_node(20.0)
    D, dD = T.D_linear()
    rY, h = t.rY, 1e-3
    for deg in (-60.5, -30.5, 10.5, 45.5, 80.5):
        p = np.radians(deg)
        gA = t.g_A(np.array([p]), dD)

        def d(x, y):
            tb = t.theta_b(x, y, np.sin(p), -np.cos(p))
            return (D(t.a_line(x, y, np.sin(p), -np.cos(p)))
                    - D(t.a_node(p + tb)))
        fd = [(d(h, rY) - d(-h, rY)) / (2 * h), (d(0, rY + h) - d(0, rY - h)) / (2 * h)]
        for k in range(2):
            assert abs(gA[k][0] - fd[k]) < 1e-6 * max(1e-3, abs(fd[k]))


def test_B_equals_e1_for_linear_D_and_A_slots():
    t = TF.FormToy(n_dir=36)
    D, dD = T.D_linear()
    r, = t.node_field(30.0, 0.5, [(D, dD)])
    e1 = r["ref"] - r["s1"]
    assert np.nanmax(np.abs(r["B"] - e1) / np.abs(e1)) < 1e-10
    for v in TF.VARIANTS:
        assert np.all(np.isfinite(r[v]))


def test_blocked_att_is_the_toys():
    t = TF.FormToy()
    t.set_node(20.0)
    s = np.linspace(0, 50, 700)
    qx, qy = -s * 0.7, t.rY + s * 0.7
    a = t.att(qx[:, None], qy[:, None], t.ox[None, :], t.oz[None, :])
    b = T.SToy.att(t, qx[:, None], qy[:, None], t.ox[None, :], t.oz[None, :])
    # the same numbers up to the summation order of the quadrature (BLAS)
    m = b > 0
    assert np.max(np.abs(a - b)[m] / b[m]) < 1e-13
    assert np.array_equal(a > 0, b > 0)


def test_forward_only():
    D, dD = T.D_linear()
    t = TF.FormToy(forward_only=True, n_dir=90, psi_offset_deg=0.25)
    r, w = t.node_field(20.0, 0.2, [(D, dD), (T.D_const()[0], None)])
    W = w["W"]
    sel = W > 1e-3 * np.nanmax(W)
    dn = t.oz < 0
    assert np.max(np.abs(r["A"][sel]) / W[sel]) < 1e-12
    assert np.max(np.abs(r["B"][sel & dn]) / W[sel & dn]) < 1e-12
    assert np.max(np.abs(r["Fd"][sel]) / W[sel]) > 1e-6


def test_out_of_plane_first_order():
    E = TF.out_of_plane_check((1e-5, 5e-6), n=50)
    assert 1.9 <= E[1e-5] / E[5e-6] <= 2.1
    assert TF.plane_check() <= 1e-12


def test_gate_text():
    if not os.path.exists(G.COPY):
        pytest.skip("copy not present")
    s = G.gate_text()
    assert s.startswith("**G2.15(a3)") and "*Pass:*" in s


def _fake_db(p):
    rng = np.random.default_rng(3)
    db = {}
    for s in G.specs(p):
        n = s.get("n_dir", 360)
        nb = {"all": 1 + len(G.QL), "lin": 1, "fwd": 2}.get(s.get("bnds"), 1)
        outs = []
        for _ in range(nb):
            o = {"s1": rng.uniform(0.5, 1.0, n), "W": rng.uniform(0.5, 1.0, n)}
            o["ref"] = o["s1"] * (1 + rng.uniform(0.02, 0.05, n))
            for v in TF.VARIANTS:
                o[v] = rng.uniform(0, 0.01, n)
                o["src_" + v] = rng.uniform(0, 0.01, n)
            outs.append(o)
        db[G.key(s)] = outs
    return db, 1.0


def test_gate_end_to_end_on_synthetic_configurations(tmp_path, monkeypatch):
    if not os.path.exists(G.COPY):
        pytest.skip("copy not present")
    monkeypatch.setattr(G, "run_all", lambda p, procs: _fake_db(p))
    out = str(tmp_path / "g")
    assert G.main(["--outdir", out]) in (0, 1)
    assert os.path.exists(os.path.join(out, "G2.15a3.md"))
    assert G.main(["--outdir", out]) == 2
