"""Tests of ``shift_cells.py`` (G2.4(b) assembly) and of the new options of
``run_solve3d.py`` (no solve).

Run: ``taskset -c 12-15 $PY -m pytest tools/cascade3d/gates/test_shift_cells.py -q``
"""

import os
import sys
import types

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import shift_cells as SC  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
CAP10_A = os.path.join(N3, "c2", "solver", "caps_M8", "cap10_A")
TAGS = ["b1", "b2", "b3", "b4"]


def test_alpha_values_of_the_entry():
    """alpha(c) as quoted in GATES.md, entry of 2026-11-30, section 2."""
    c = [0.0, 0.05, 0.1, 0.15, 0.25, 0.5]
    want = [3.93, 2.00, 1.21, 0.85, 0.51, 0.23]
    # the entry rounds alpha(0.05) = 1.995 deg to 2.00
    assert np.allclose(SC.alpha_deg(c), want, atol=0.006)
    assert SC.alpha_deg(1.0) == 0.0
    d = SC.displacement(0.0, 90.0)
    assert np.allclose(d, [SC.alpha_deg(0.0), 0.0], atol=1e-15)


def test_six_point_weights_quadratic_exact():
    sh = np.array(SC.SIX)
    ok, cond = SC.is_unisolvent(sh, SC.SPACES["quad"])
    assert ok and cond < 100
    rng = np.random.default_rng(1)
    d = rng.uniform(-5, 5, (200, 2))
    w = SC.interp_weights(sh, SC.SPACES["quad"], d)
    assert np.allclose(w.sum(-1), 1.0, atol=1e-13)
    co = rng.normal(size=6)

    def f(p):
        x, y = p[..., 0], p[..., 1]
        return (
            co[0]
            + co[1] * x
            + co[2] * y
            + co[3] * x * x
            + co[4] * y * y
            + co[5] * x * y
        )

    assert np.allclose(w @ f(sh), f(d), rtol=1e-12, atol=1e-12)
    # a set that is not unisolvent in the quadratic space (six points on a line)
    bad = np.array([(0.0, v) for v in (-4, -2, 0, 1, 2, 4)])
    assert not SC.is_unisolvent(bad, SC.SPACES["quad"])[0]


def test_parse_space():
    assert SC.parse_space("1,x,y,xx,yy,xy") == SC.SPACES["quad"]
    assert SC.parse_space("1,y,yy,yyy,yyyy,x")[-2:] == ((0, 4), (1, 0))
    assert SC.space_label(SC.SPACES["quad"]) == "1,x,y,xx,yy,xy"
    with pytest.raises(ValueError):
        SC.parse_space("x,y")


@pytest.fixture(scope="module")
def cap10a():
    if not os.path.exists(os.path.join(CAP10_A, "tangents_b4.npz")):
        pytest.skip("stored tangents of cap10_A not available")
    import run_solve3d as RS

    return RS.load_tangents(CAP10_A, TAGS)


def _copies(ld, scales=None):
    out = []
    for i, s in enumerate(SC.SIX):
        d = dict(ld)
        d["dI"] = ld["dI"] * (1.0 if scales is None else scales[i])
        d["shift"] = s
        out.append(d)
    return out


def test_n_copies_return_cap10_a(cap10a):
    """(i) six copies of the stored tangents of cap10_A give the cells of cap10_A."""
    ref = np.load(os.path.join(CAP10_A, "cells_M8.npz"))
    r = SC.cells(None, SC.SPACES["quad"], loaded=_copies(cap10a), check_meta=False)
    rel = np.abs(r["phi_cut"] - ref["phi_cut"]) / ref["phi_cut"]
    assert rel.max() < 1e-12, rel.max()
    assert np.array_equal(r["phi_0"], ref["phi_0"])
    assert r["quad_rel_change_2nq"] < 1e-6


def test_zero_displacement_returns_shift_zero(cap10a):
    """(ii) with alpha forced to 0 the cells are those of the shift-0 input."""
    import run_solve3d as RS
    import tempfile

    scales = [1.0, 1.7, 0.3, -0.8, 2.5, 0.6]
    r = SC.cells(
        None,
        SC.SPACES["quad"],
        loaded=_copies(cap10a, scales),
        check_meta=False,
        alpha=lambda mu: np.zeros_like(mu),
    )
    ref = np.load(os.path.join(CAP10_A, "cells_M8.npz"))
    rel = np.abs(r["phi_cut"] - ref["phi_cut"]) / ref["phi_cut"]
    assert rel.max() < 1e-12, rel.max()
    del RS, tempfile


def test_quadratic_field_reproduced_at_any_shift(cap10a):
    """(iii) a field exactly quadratic in the shift is reproduced at arbitrary d
    (alpha up to 5 deg, varying with the ground node)."""
    import assemble3d as A3

    rng = np.random.default_rng(7)
    base = cap10a["dI"]
    co = [base * rng.normal(0.0, 0.3, (base.shape[0], 1, 1, 1)) for _ in range(6)]

    def field(p):  # p (..., 2) -> coefficient set
        x, y = p[..., 0] / 4.0, p[..., 1] / 4.0
        return (
            co[0]
            + co[1] * x
            + co[2] * y
            + co[3] * x * x
            + co[4] * y * y
            + co[5] * x * y
        )

    loaded = []
    for s in SC.SIX:
        d = dict(cap10a)
        d["dI"] = field(np.array(s))
        d["shift"] = s
        loaded.append(d)
    mu0 = cap10a["mu0"]

    def alpha(mu):
        return 5.0 * (1.0 - mu) ** 2 * (0.5 + 0.5 * np.cos(7 * mu))

    r = SC.cells(None, SC.SPACES["quad"], loaded=loaded, check_meta=False, alpha=alpha)
    # independent evaluation: the field itself at each node's displacement, bin
    # means by a 64-point rule per bin
    nodes, qw = SC.bin_quadrature(A3.AZ_EDGES, 64)
    al = alpha(mu0)
    Iaz = np.zeros((12,) + cap10a["I0"].shape)
    for b in range(12):
        for q in range(64):
            ph = np.radians(nodes[b, q])
            acc = np.zeros(cap10a["I0"].shape)
            for k in range(mu0.size):
                p = al[k] * np.array([np.sin(ph), np.cos(ph)])
                dI = field(p)[..., k]
                acc[..., k] = SC.series(dI, cap10a["tangents"], [nodes[b, q]])[0]
            Iaz[b] += qw[b, q] * acc
    Iaz += cap10a["I0"][None]
    want = A3.azimuth_cells(mu0, Iaz, cap10a["ks"])
    rel = np.abs(r["phi_cut"] - want) / np.abs(want)
    assert rel.max() < 1e-10, rel.max()


def test_run_options_default_to_the_freeze(tmp_path, monkeypatch):
    """The new options of ``run`` default to the frozen behaviour."""
    import boundary as B
    import run_solve3d as RS

    seen = {}
    monkeypatch.setattr(RS, "cmd_run", lambda a: seen.setdefault("a", a))
    RS.main(["run", str(tmp_path)])
    a = seen["a"]
    assert a.sky_dir == RS.SKY_DIR and a.h_ref == 0.0 and a.half_width == 10.0
    assert RS.parse_shift(a.shift) == (0.0, 0.0)
    g = B.LocationGrid((5.0, 2.5), 10.0)
    assert np.array_equal(g.cap_weights(10.0), g.cap_weights(10.0, shift=(0.0, 0.0)))
    with pytest.raises(SystemExit):
        RS.parse_shift("1")
    # the wide grid of the tables at 15 km holds the shifted caps
    g15 = B.LocationGrid((5.0, 2.5), 15.0)
    assert g15.n == 91
    W = g15.cap_weights(10.0, shift=(4.0, 4.0))
    assert np.isclose(W.sum(), 1.0) and np.any(W[g15.x == 15.0] > 0)
    with pytest.raises(ValueError):
        g.cap_weights(10.0, shift=(4.0, 0.0))


@pytest.fixture(scope="module")
def small_geometry():
    import grid
    import kernelset as K
    import rays

    ksp = os.path.join(N3, "kernels", "mc_close", "ks_mc_pool2000_L32_losson.npz")
    if not os.path.exists(ksp):
        pytest.skip("kernel set not available")
    atm = grid.CorsikaAtmosphere(r_e=6371e5)
    lev = grid.make_levels(atm, spec=((50.0, 5.0), (70.0, 10.0), (np.inf, 20.0)))
    fam = grid.LineFamily(
        np.array([1.0, 0.6, 0.3, 0.12, 0.05]), lev[:-1][::2], r_e=6371e5
    )
    return rays.Rays(atm, lev, fam, n_sub=2, dX_max=50.0), K.KernelSet.load(ksp)


def test_run_boundary_directory_altitude_and_shift(tmp_path, small_geometry):
    """``run_boundary`` reads the tables of ``--sky-dir`` named for ``--h-ref``,
    applies ``--shift`` to the cap weights and refuses a table whose stored
    altitude differs."""
    import shutil

    import assemble3d as A3
    import boundary as B
    import run_solve3d as RS

    ry, ks = small_geometry
    site = B.table_path(RS.SKY_DIR, (0.0, 0.0), 0.0)
    if not os.path.exists(site):
        pytest.skip("site table not available")
    # a copy of the h_ref = 0 site table under the name of a 15 km table
    fake = B.table_path(str(tmp_path), (0.0, 0.0), 15.0)
    shutil.copy(site, fake)
    a = types.SimpleNamespace(
        spacing="5,2.5",
        half_width=15.0,
        shift="0,0",
        cap=0.0,
        xy="0,0",
        sky_dir=str(tmp_path),
        h_ref=15.0,
        e_moments=0,  # the frozen scheme (level 1 is the setting since G2.9)
    )
    with pytest.raises(SystemExit, match="h_ref"):
        RS.run_boundary(a, ry, ks)
    a.h_ref, a.sky_dir = 0.0, RS.SKY_DIR
    Dc, used, where = RS.run_boundary(a, ry, ks)
    assert [u[2] for u in used] == [site]
    assert where["h_ref_km"] == 0.0 and where["shift_deg"] == [0.0, 0.0]
    assert where["half_width_deg"] == [15.0, 15.0]
    gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
    ref = A3.location_deficit(
        B.SkyTable.load(site), gw, ks, B.chain_weights(ry, B.line_nodes())
    )
    assert np.array_equal(Dc, ref)
    a.shift = "1,0"
    with pytest.raises(SystemExit, match="needs a cap"):
        RS.run_boundary(a, ry, ks)


# ---------------------------------------------------------------------------
# g2_4.py b on synthetic solves (no solve)
# ---------------------------------------------------------------------------
def _fake_solves(root, scale_of_shift):
    """Six solve directories made from the stored tangents of cap10_A, relabelled
    as shifted solves at 15 km, with dI multiplied by ``scale_of_shift(s)``."""
    import json

    dirs = []
    for k, s in enumerate(SC.SIX):
        d = os.path.join(root, f"s{k}")
        os.makedirs(d)
        for t in TAGS:
            f = dict(np.load(os.path.join(CAP10_A, f"tangents_{t}.npz")))
            c = json.loads(str(f["cost_json"]))
            c["boundary"].update(
                {
                    "shift_deg": list(s),
                    "h_ref_km": 15.0,
                    "half_width_deg": [15.0, 15.0],
                    "sky_dir": "/fake/sky15",
                }
            )
            f["cost_json"] = json.dumps(c)
            f["dI"] = f["dI"] * scale_of_shift(np.array(s))
            np.savez(os.path.join(d, f"tangents_{t}.npz"), **f)
        dirs.append(d)
    return dirs


def test_gate_texts_are_quoted_verbatim():
    import g2_4

    gates = os.path.join(_HERE, "..", "GATES.md")
    if not os.path.exists(gates):
        pytest.skip("GATES.md not available")
    txt = open(gates).read()
    assert g2_4.GATE_B_1123 in txt and g2_4.ENTRY_1130 in txt
    assert g2_4.GATE_B_1123.startswith("**G2.4, the two variations.**")
    assert "moves by more than 0.5%." in g2_4.GATE_B_1123
    assert g2_4.ENTRY_1130.startswith("### 2026-11-30. G2.4(b)")
    assert g2_4.ENTRY_1130.rstrip().endswith("bit for bit.")


@pytest.mark.parametrize("eps, want", [(0.001, 0), (0.3, 1)])
def test_g2_4b_synthetic(tmp_path, cap10a, eps, want):
    """A small quadratic dependence on the shift passes; doubling the cutoff part
    fails; a cells file that is not the assembly of its solves is refused; the
    result files are never overwritten."""
    import json

    import g2_4

    dirs = _fake_solves(
        str(tmp_path / "solves"),
        lambda s: 1.0 + eps * (1.0 + 0.1 * s[0] - 0.2 * s[1] + 0.05 * s[0] * s[1]),
    )
    v = str(tmp_path / "V_A.npz")
    SC.main([v, "--solves", ",".join(dirs)])
    with pytest.raises(SystemExit, match="exists"):
        SC.main([v, "--solves", ",".join(dirs)])
    a = os.path.join(CAP10_A, "cells_M8.npz")
    b = os.path.join(N3, "c2", "solver", "caps_M8", "cap10_B", "cells_M8.npz")
    if not os.path.exists(b):
        pytest.skip("cells of cap10_B not available")
    out = str(tmp_path / "res")
    args = [
        "--cells-v",
        v,
        "--cells-a",
        a,
        "--cells-b",
        b,
        "--solve-a",
        CAP10_A,
        "--outdir",
        out,
    ]
    assert g2_4.main_b(args) == want
    res = json.load(open(os.path.join(out, "G2.4b.json")))
    assert res["verdict"] == ("PASS" if want == 0 else "FAIL")
    md = open(os.path.join(out, "G2.4b.md")).read()
    assert g2_4.GATE_B_1123 in md and g2_4.ENTRY_1130 in md
    assert len(res["worst_per_band"]) == 10 and len(res["worst_per_row"]) == 10
    assert np.shape(res["mean_move"]) == (4, 10, 10)
    with pytest.raises(SystemExit, match="exists"):
        g2_4.main_b(args)
    # a planted cell: the file is no longer the assembly of its solves
    f = dict(np.load(v))
    f["phi_cut"] = f["phi_cut"].copy()
    f["phi_cut"][0, 3, 0, 2] *= 1.01
    v2 = str(tmp_path / "V_A_planted.npz")
    np.savez(v2, **f)
    args2 = [
        "--cells-v",
        v2,
        "--cells-a",
        a,
        "--cells-b",
        b,
        "--solve-a",
        CAP10_A,
        "--outdir",
        str(tmp_path / "res2"),
    ]
    with pytest.raises(SystemExit, match="not the assembly"):
        g2_4.main_b(args2)
    # the base must be h_ref = 0 at half-width 10: swapped sides are refused
    args3 = [
        "--cells-v",
        v,
        "--cells-a",
        a,
        "--cells-b",
        b,
        "--solve-a",
        dirs[0],
        "--outdir",
        str(tmp_path / "res3"),
    ]
    with pytest.raises(SystemExit):
        g2_4.main_b(args3)
