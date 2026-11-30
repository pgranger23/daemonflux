"""Tests of WP-F for G2.4(b): the rotated assembly (``shift_cells.py --rotate``),
the band and V_A^rot of ``g2_4.py b``, the states (``g24b_states.py``) and the
cap-10 state slot of ``g2_3_file.py`` (no solve).

Run: ``taskset -c 12-15 $PY -m pytest tools/cascade3d/gates/test_g24b_post.py -q``
"""

import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import shift_cells as SC  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
CAPS = os.path.join(N3, "c2", "solver", "caps_M8")
CAP10_A = os.path.join(CAPS, "cap10_A")
TAGS = ["b1", "b2", "b3", "b4"]


@pytest.fixture(scope="module")
def cap10a():
    if not os.path.exists(os.path.join(CAP10_A, "tangents_b4.npz")):
        pytest.skip("stored tangents of cap10_A not available")
    import run_solve3d as RS

    return RS.load_tangents(CAP10_A, TAGS)


def _copies(ld, scales):
    out = []
    for s, k in zip(SC.SIX, scales):
        d = dict(ld)
        d["dI"] = ld["dI"] * k
        d["shift"] = s
        out.append(d)
    return out


# ------------------------------------------------------------- the rotation
def test_delta_against_the_direct_construction_on_the_sphere():
    """Sign and size of delta against ``g2_4b_pre.geodesic`` (the construction of
    the flat-shift estimate) at the site, and its first order."""
    import boundary as B
    import g2_4b_pre as P

    rs = B.pos_from_xy(0.0, 0.0)[0]
    lat = np.radians(B.SITE[0])
    for al in (3.928, 1.995, 0.5):
        for az in (15.0, 90.0, 135.0, 250.0, 345.0):
            _p, fwd = P.geodesic(rs, az, al)
            want = (fwd - az + 180.0) % 360.0 - 180.0
            got = float(SC.frame_rotation_deg(al, az))
            assert abs(got - want) < 1e-9
            first = np.degrees(np.radians(al) * np.tan(lat) * np.sin(np.radians(az)))
            assert abs(got - first) < 0.02 * al**2 + 1e-3  # second order in alpha
    # going east in the northern hemisphere the great circle turns south: delta > 0
    assert SC.frame_rotation_deg(3.928, 90.0) > 2.8
    assert SC.frame_rotation_deg(3.928, 270.0) < -2.8
    assert abs(SC.frame_rotation_deg(3.928, 0.0)) < 1e-12
    assert SC.frame_rotation_deg(0.0, 90.0) == 0.0


def test_rotation_off_and_delta_zero_are_the_flat_result(cap10a):
    """Off: today's path; on with delta forced to 0: the flat cells bit for bit."""
    ld = _copies(cap10a, [1.0, 1.03, 0.97, 1.05, 0.95, 1.01])
    flat = SC.cells(None, SC.SPACES["quad"], loaded=ld, check_meta=False)
    zero = SC.cells(
        None,
        SC.SPACES["quad"],
        loaded=ld,
        check_meta=False,
        rotate=True,
        delta=lambda a, p: np.zeros(np.broadcast(a, p).shape),
    )
    assert np.array_equal(flat["phi_cut"], zero["phi_cut"])
    assert zero["n_q"] == 16 and zero["rotate"]
    assert "rotate" not in flat
    rot = SC.cells(None, SC.SPACES["quad"], loaded=ld, check_meta=False, rotate=True)
    assert not np.array_equal(rot["phi_cut"], flat["phi_cut"])
    assert rot["quad_rel_change_2nq"] < 1e-6
    assert np.isclose(rot["delta_max_deg_mu0"][0], 2.908, atol=2e-3)  # mu0 = 0
    assert rot["delta_max_deg_mu0"][-1] < 1e-12  # vertical


def test_known_harmonic_read_at_phi_plus_delta(cap10a):
    """A field with only the order 1 (cosine) in every solve: the bin means are
    those of cos(phi + delta(phi)); a constant delta is checked analytically, the
    true delta against a dense independent rule."""
    import assemble3d as A3

    ld = cap10a
    k1 = ld["tangents"].index((1, "c"))
    amp = ld["dI"][k1]
    dI = np.zeros_like(ld["dI"])
    dI[k1] = amp
    solves = [(dI, ld["tangents"])] * 6
    I0, mu0 = ld["I0"], ld["mu0"]
    e = np.radians(np.asarray(A3.AZ_EDGES))

    def table(delta, n_q=16):
        return SC.shifted_azimuth_table(
            I0,
            mu0,
            solves,
            np.array(SC.SIX),
            SC.SPACES["quad"],
            A3.AZ_EDGES,
            n_q,
            rotate=True,
            delta=delta,
        )

    d0 = np.radians(10.0)
    got = table(lambda a, p: np.full(np.broadcast(a, p).shape, 10.0))
    mean = (np.sin(e[1:] + d0) - np.sin(e[:-1] + d0)) / np.diff(e)
    want = I0[None] + mean[:, None, None, None] * amp[None]
    assert np.allclose(got, want, rtol=1e-13, atol=1e-13 * np.abs(want).max())
    got = table(None)
    al = SC.alpha_deg(mu0)
    n = 4000
    for b in range(12):
        ph = np.linspace(np.degrees(e[b]), np.degrees(e[b + 1]), n + 1)
        ph = 0.5 * (ph[1:] + ph[:-1])
        dl = SC.frame_rotation_deg(al[None, :], ph[:, None])
        m = np.cos(np.radians(ph)[:, None] + np.radians(dl)).mean(0)  # (n_mu0,)
        w = I0 + m[None, None, :] * amp
        assert np.allclose(got[b], w, rtol=0, atol=1e-6 * np.abs(amp).max())


# ------------------------------------------------------------ band, states
def test_band():
    import g2_4

    pa = np.ones((4, 10, 10, 12))
    for m1, inside in (
        (0.0040, False),
        (0.00456, True),
        (0.0050, True),
        (0.00555, True),
        (0.0060, False),
    ):
        pv = pa.copy()
        pv[1, 2, 3, 4] = 1.0 + m1
        r = g2_4.band_b(pv, pa)
        assert np.isclose(r["max_move"]["1"], m1)
        assert np.isclose(r["max_move"]["0.9"], 0.9 * m1)
        assert np.isclose(r["max_move"]["1.1"], 1.1 * m1)
        assert r["inside_band"] is inside


def test_addition_quoted_verbatim():
    import g2_4

    gates = os.path.join(_HERE, "..", "GATES.md")
    if not os.path.exists(gates):
        pytest.skip("GATES.md not available")
    txt = open(gates).read()
    assert g2_4.ADDITION_1130 in txt
    assert g2_4.ADDITION_1130.startswith("**Addition of 2026-11-30")


def test_states_arithmetic_and_checks(tmp_path):
    import g24b_states as GS

    rng = np.random.default_rng(3)
    ax = {
        "e_band_edges_GeV": np.arange(11.0),
        "cosz_edges": np.linspace(0, 1, 11),
        "azimuth_edges_deg": np.linspace(0, 360, 13),
        "species": np.array(["nue", "antinue", "numu", "antinumu"]),
    }
    p0 = rng.uniform(1, 2, (4, 10, 10))
    mk = {
        k: dict(
            ax, phi_0=p0, phi_cut=p0[..., None] * rng.uniform(0.5, 1, (4, 10, 10, 12))
        )
        for k in "bax"
    }
    pc, q0 = GS.state(mk["b"], mk["a"], mk["x"], 1.1)
    assert np.array_equal(
        pc, mk["b"]["phi_cut"] + 1.1 * (mk["x"]["phi_cut"] - mk["a"]["phi_cut"])
    )
    assert np.array_equal(q0, p0)
    pc, _ = GS.state(mk["b"], mk["a"], mk["x"], None)
    assert np.array_equal(pc, mk["x"]["phi_cut"])
    bad = dict(mk["x"], phi_0=p0 * 1.0001)
    with pytest.raises(SystemExit, match="phi_0"):
        GS.state(mk["b"], mk["a"], bad, 1.0)


@pytest.fixture(scope="module")
def frozen():
    need = [
        os.path.join(CAPS, c, "cells_M8.npz") for c in ("cap10_A", "cap10_B", "cap5_B")
    ]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("frozen cells not available")
    return need


def test_state_files_and_g2_3_slot(tmp_path, frozen):
    """B + 0 (A - A) is B; the solver file with that state equals the frozen one in
    every array and says that it mixes states; V_A as is keeps X."""
    import g24b_states as GS
    import g2_3_file as GF

    a_cells, b_cells, _c5 = frozen
    s1 = str(tmp_path / "state_A_lam1.npz")  # X = A: B + (A - A) = B
    GS.main([s1, "--x", a_cells, "--lam", "1"])
    st = np.load(s1)
    assert np.array_equal(st["phi_cut"], np.load(b_cells)["phi_cut"])
    assert float(st["lam"]) == 1.0 and not bool(st["x_rotated"])
    for k in (
        "phi_cut_M8",
        "phi_0",
        "e_band_edges_GeV",
        "cosz_edges",
        "azimuth_edges_deg",
        "species",
        "tags",
    ):
        assert k in st.files
    with pytest.raises(SystemExit, match="exists"):
        GS.main([s1, "--x", a_cells])
    s2 = str(tmp_path / "state_asis.npz")
    GS.main([s2, "--x", a_cells, "--as-is"])
    assert np.array_equal(np.load(s2)["phi_cut"], np.load(a_cells)["phi_cut"])
    assert np.isnan(float(np.load(s2)["lam"]))
    f0, f1 = str(tmp_path / "solver_frozen.npz"), str(tmp_path / "solver_state.npz")
    base = [
        "--cap10",
        os.path.join(CAPS, "cap10_B"),
        "--cap5",
        os.path.join(CAPS, "cap5_B"),
    ]
    GF.main(base + ["--out", f0])
    GF.main(base + ["--cap10-cells", s1, "--out", f1])
    x0, x1 = np.load(f0), np.load(f1)
    for k in x0.files:
        if k != "info_json":
            assert np.array_equal(x0[k], x1[k], equal_nan=x0[k].dtype.kind == "f"), k
    i0, i1 = json.loads(str(x0["info_json"])), json.loads(str(x1["info_json"]))
    assert "mixed_states" not in i0 and "cap10_state" not in i0
    assert "cap5_B" in i1["mixed_states"] and i1["cap10_state"]["lam"] == 1.0
    assert i1["sources"]["cap10"][0] == s1
    with pytest.raises(SystemExit, match="not a state file"):
        GF.main(base + ["--cap10-cells", b_cells, "--out", str(tmp_path / "x.npz")])
