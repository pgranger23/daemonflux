"""Tests of the toy of stage 2 on the sphere (order V, V2a; no solve): its geometry
against finite differences, the mirror of the attenuation, the forward-only limit,
the rotation of the frame, the gate script's analysis on a synthetic set of
configurations and its refusal to overwrite.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_stage2_toy_sphere.py -q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_15a2 as G  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402


def test_grammage_converged():
    rng = np.random.default_rng(1)
    qx = rng.uniform(-300, 300, 500)
    qy = 6371.0 + rng.uniform(0.5, 69.0, 500)
    ps = rng.uniform(-np.pi, np.pi, 500)
    a = T.SToy(n_gl=10)
    b = T.SToy(n_gl=40)
    for t in (a, b):
        t.set_node(20.0)
    x = a.att(qx, qy, np.sin(ps), -np.cos(ps))
    y = b.att(qx, qy, np.sin(ps), -np.cos(ps))
    ok = y > 1e-25
    assert np.max(np.abs(x[ok] - y[ok]) / y[ok]) < 1e-7


def test_member_and_gradients_against_differences():
    """g_loc is the gradient of the member at a fixed local frame; g_d the gradient
    of (true boundary - stage 1's reading) at a fixed 3D direction."""
    t = T.SToy()
    t.set_node(20.0)
    D, dD = T.D_linear()
    rY, h = t.rY, 1e-3
    for deg in (-60.5, -30.5, 10.5, 45.5, 80.5):
        p = np.radians(deg)
        g = t.grads(np.array([p]), D, dD, eps=1e-5)

        def m3(x, y, ps):
            return D(t.a_line(x, y, np.sin(ps), -np.cos(ps)))

        def th(x, y):
            return np.arctan2(x, y)
        gl = [(m3(h, rY, p - th(h, rY)) - m3(-h, rY, p - th(-h, rY))) / (2 * h),
              (m3(0, rY + h, p) - m3(0, rY - h, p)) / (2 * h)]

        def d(x, y):
            tb = t.theta_b(x, y, np.sin(p), -np.cos(p))
            return m3(x, y, p) - D(t.a_node(p + tb))
        gd = [(d(h, rY) - d(-h, rY)) / (2 * h), (d(0, rY + h) - d(0, rY - h)) / (2 * h)]
        for k in range(2):
            assert abs(g["loc"][k][0] - gl[k]) < 1e-6 * max(1e-3, abs(gl[k]))
            # g_d uses dm/dpsi by differences on the 1 deg grid: O(dpsi^2)
            assert abs(g["d"][k][0] - gd[k]) < 2e-3 * max(1e-3, abs(gd[k]))


def test_mirror_attenuation_equals_direct():
    t = T.SToy(n_dir=36)
    t.set_node(20.0)
    D, dD = T.D_linear()
    c = 10
    o_direct, att_c = t.ray(c, 0.5, [(D, dD)])
    cm = t.n - 1 - c
    o_m, _ = t.ray(cm, 0.5, [(D, dD)])
    o_mm, _ = t.ray(cm, 0.5, [(D, dD)], att=att_c[:, ::-1])
    for k in ("ref", "s1", "W", "F", "F0"):
        assert abs(o_m[0][k] - o_mm[0][k]) <= 1e-12 * max(1e-30, abs(o_m[0][k]))


def test_forward_only_stage1_exact_and_F_vanishes_with_the_grid():
    D, dD = T.D_linear()
    Dc = T.D_const()[0]
    vals = []
    for nd, dz in ((90, 0.2), (180, 0.1)):
        t = T.SToy(forward_only=True, n_dir=nd, psi_offset_deg=0.25)
        r, w = t.node_field(20.0, dz, [(D, dD), (Dc, None)])
        W = w["W"]
        sel = (W > 1e-3 * np.nanmax(W)) & (t.oz < 0)
        assert np.max(np.abs(r["ref"] - r["s1"])[sel] / W[sel]) < 1e-12
        vals.append((np.max(np.abs(r["F"][sel]) / W[sel]),
                     np.max(np.abs(r["F1"][sel]) / W[sel])))
    assert vals[1][0] < vals[0][0] / 2.5            # O(dpsi^2)
    assert vals[1][1] > 10 * vals[1][0]              # (ii) left out does not vanish


def test_rotation_of_the_frame():
    for m, mp, a in ((1, 8, 0.3137), (7, 8, -2.5), (8, 8, 1.234)):
        r = T.rotation_test(m, mp, alpha=a)
        assert r["toy"] <= 1e-14 and r["solver_azimuth"] <= 1e-14


def test_lam_set():
    t = T.SToy()
    lam = T.lam_set(t)
    assert lam.size == 22
    dep = np.degrees(T.elevation(t)[lam])
    assert np.allclose(np.sort(np.unique(np.round(dep, 6))), np.arange(2.5, 12.6, 1.0))
    assert np.all(t.oz[lam] < 0)


def test_gate_text():
    if not os.path.exists(G.COPY):
        pytest.skip("copy not present")
    s = G.gate_text()
    assert s.startswith("**G2.15(a2)") and "*Pass:*" in s


def _fake_db(p):
    rng = np.random.default_rng(3)
    db = {}
    for s in G.specs(p):
        n = s.get("n_dir", 360)
        nb = {"all": 1 + len(G.QL), "lin": 1, "fwd": 2}.get(s.get("bnds"), 1)
        outs = []
        for _ in range(nb):
            o = {k: rng.uniform(0.5, 1.0, n) for k in ("ref", "s1", "W")}
            o["ref"] = o["s1"] * (1 + rng.uniform(0.02, 0.05, n))
            for v in T.VARIANTS:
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
    rc = G.main(["--outdir", out])
    assert rc in (0, 1)
    assert os.path.exists(os.path.join(out, "G2.15a2.md"))
    assert os.path.exists(os.path.join(out, "G2.15a2.json"))
    assert G.main(["--outdir", out]) == 2              # never overwritten
