"""Tests of ``gates/g2_9.py`` (G2.9 as fixed on 2026-12-01: the moment levels) on
synthetic solve directories, and of the option ``--e-moments`` of
``run_solve3d.py`` (no solve).

Run: ``PYTHONDONTWRITEBYTECODE=1 taskset -c 4-7 $PY -m pytest
tools/cascade3d/gates/test_g2_9.py -q -p no:cacheprovider --basetemp=...``
"""

import argparse
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_9 as G  # noqa: E402

BATCH = (("0c", "1c", "1s", "2c", "2s"), ("3c", "3s", "4c", "4s"),
         ("5c", "5s", "6c", "6s"), ("7c", "7s", "8c", "8s"))
GUARD = {"shape": 0.1, "integral": 0.1, "loss": 0.1, "simpson": None}
N3 = G.N3


def make_dir(d, level, phi_cut, phi_0, spacing=(5.0, 1.25), primal=None, e_sub=1):
    os.makedirs(d, exist_ok=True)
    I, Fg = primal if primal is not None else (np.ones((3, 4, 5)), np.ones((3, 2)))
    for t, orders in zip(G.TAGS, BATCH):
        b = {"cap_deg": 10.0, "spacing_deg": list(spacing)}
        if level != 0:
            b.update({"h_ref_km": 0.0, "shift_deg": [0.0, 0.0], "e_moments": level})
        if e_sub != 1:
            b["e_sub"] = e_sub
        cost = {"boundary": b, "M": 8, "ks_sha256": G.KS_SHA, "guard": GUARD}
        np.savez(os.path.join(d, f"tangents_{t}.npz"), cost_json=json.dumps(cost),
                 orders=np.array([int(o[:-1]) for o in orders]),
                 parts=np.array([o[-1] for o in orders]), I=I, F_ground=Fg)
    np.savez(os.path.join(d, "cells_M8.npz"), phi_cut=phi_cut, phi_0=phi_0,
             species=np.array(["nue", "antinue", "numu", "antinumu"]),
             e_band_edges_GeV=0.1 * 10.0 ** (np.arange(11) / 5.0))


def gates_files(tmp_path):
    p = tmp_path / "GATES.md"
    p.write_text("x\n\n**G2.9 Energy grid of the boundary term (gated).** text\n"
                 "- Pass. " + G.LIMIT_TEXT + " Why.\n\n**G2.10 next**\n")
    q = tmp_path / "FIXED.md"
    q.write_text("y\n**2026-12-01. G2.9: the variation, fixed here before ...**\n"
                 "- moments\n\n**The split of the envelope.** z\n")
    return str(p), str(q)


def levels(tmp_path, dK1, dK2, bad_primal=False):
    rng = np.random.default_rng(0)
    phi_0 = rng.uniform(1, 2, (4, 10, 10))
    K0 = rng.uniform(0.3, 0.95, (4, 10, 10, 12))
    out = []
    for n, K in enumerate((K0, K0 + dK1, K0 + dK1 + dK2)):
        d = str(tmp_path / f"L{n}")
        pr = None
        if bad_primal and n == 2:
            pr = (np.ones((3, 4, 5)) * (1 + 1e-16 * 4), np.ones((3, 2)))
        make_dir(d, n, K * phi_0[..., None], phi_0, primal=pr)
        out.append(d)
    return out


def run(tmp_path, dirs, name="G2.9"):
    g, f = gates_files(tmp_path)
    return G.main(["--level0", dirs[0], "--level1", dirs[1], "--level2", dirs[2],
                   "--outdir", str(tmp_path / "out"), "--name", name, "--gates", g,
                   "--fixed", f, "--no-recompute"])


def read(tmp_path, name="G2.9"):
    return json.load(open(tmp_path / "out" / f"{name}.json"))


def test_pass(tmp_path):
    assert run(tmp_path, levels(tmp_path, 9e-4, 1e-4)) == 0
    r = read(tmp_path)
    assert r["verdict"] == "PASS" and r["limit"] == 0.001
    assert abs(r["level1_vs_0"]["mean_signed_dK"] - 9e-4) < 1e-12


def test_level1_becomes_the_setting(tmp_path):
    assert run(tmp_path, levels(tmp_path, 3.6e-3, 1.5e-4)) == 1
    r = read(tmp_path)
    assert r["verdict"] == "FAIL" and "--e-moments 1" in r["what_follows"]
    assert r["level1_vs_0"]["n_above_1e-3"] == 4800
    assert r["level1_vs_0"]["n_above_5e-3"] == 0
    md = open(tmp_path / "out" / "G2.9.md").read()
    assert G.LIMIT_TEXT in md and "- moments" in md


def test_neither(tmp_path):
    assert run(tmp_path, levels(tmp_path, 3e-3, 1.2e-3)) == 1
    assert "back to the PI" in read(tmp_path)["what_follows"]


def test_refusals(tmp_path):
    dirs = levels(tmp_path, 1e-4, 1e-5)
    assert run(tmp_path, dirs) == 0
    with pytest.raises(SystemExit):
        run(tmp_path, dirs)                                     # never overwritten
    g, f = gates_files(tmp_path)
    with pytest.raises(SystemExit):                             # levels swapped
        G.main(["--level0", dirs[0], "--level1", dirs[2], "--level2", dirs[1],
                "--outdir", str(tmp_path / "o2"), "--gates", g, "--fixed", f,
                "--no-recompute"])
    d = str(tmp_path / "esub")
    c = np.load(os.path.join(dirs[1], "cells_M8.npz"))
    make_dir(d, 1, c["phi_cut"], c["phi_0"], e_sub=4)
    with pytest.raises(SystemExit):                             # an e_sub solve
        G.main(["--level0", dirs[0], "--level1", d, "--level2", dirs[2],
                "--outdir", str(tmp_path / "o3"), "--gates", g, "--fixed", f,
                "--no-recompute"])


def test_primal_must_be_bit_for_bit(tmp_path):
    dirs = levels(tmp_path, 3e-3, 1e-4, bad_primal=True)
    with pytest.raises(SystemExit, match="primal"):
        run(tmp_path, dirs)


def test_quotes_are_in_the_files():
    if not (os.path.exists(G.GATES) and os.path.exists(G.FIXED)):
        pytest.skip("gate files not available")
    t = G.gate_text()
    assert t.startswith("**G2.9 Energy grid") and "**G2.10" not in t
    f = G.fixed_text()
    assert "Level 0: g = c = 0" in f and "The split of the envelope" not in f


# ---------------------------------------------------------------- run_solve3d
def _args(**kw):
    import run_solve3d as RS

    d = dict(spacing="5,1.25", half_width=10.0, shift="0,0", cap=10.0, xy="0,0",
             sky_dir=RS.SKY_DIR, h_ref=0.0, e_sub=1)
    d.update(kw)
    return argparse.Namespace(**d)


@pytest.fixture(scope="module")
def geom():
    import g2_7

    if not os.path.exists(g2_7.KS_PATH):
        pytest.skip("kernel set not available")
    ry, ks, _sha = g2_7.build_geometry()
    return ry, ks


def test_e_moments_0_is_the_frozen_boundary(geom):
    """Since G2.9 the setting is level 1: nothing said equals --e-moments 1 bit for
    bit; --e-moments 0 runs the frozen path (``grid_deficit`` with
    ``GroupWeights``) bit for bit; order 0 through EnergyMoments with unclipped
    chains agrees with the frozen path to rounding."""
    import boundary as B
    import run_solve3d as RS
    import assemble3d as A3

    ry, ks = geom
    assert RS.DEFAULT_E_MOMENTS == 1
    D_n, u_n, w_n = RS.run_boundary(_args(), ry, ks)
    D_1, u_1, w_1 = RS.run_boundary(_args(e_moments=1), ry, ks)
    assert np.array_equal(D_n, D_1) and u_n == u_1 and w_n == w_1
    assert w_n["e_moments"] == 1
    D_0, u_0, w_0 = RS.run_boundary(_args(e_moments=0), ry, ks)
    assert w_0["e_moments"] == 0 and not np.array_equal(D_0, D_1)
    _i, b0 = A3.b0_rows(ks)
    grid = B.LocationGrid((5.0, 1.25), 10.0)
    W = grid.cap_weights(10.0)
    cw = B.chain_weights(ry, B.line_nodes())
    gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
    D_f, _u = A3.grid_deficit(RS.SKY_DIR, grid, W, gw, ks, cw)
    assert np.array_equal(D_0, D_f)
    EM = B.EnergyMoments(ks.e_bins, ks.e_grid, np.asarray(b0, float), 0)
    D = None
    for p in np.flatnonzero(W):
        t = B.SkyTable.load(B.table_path(RS.SKY_DIR, (grid.x[p], grid.y[p])))
        x = W[p] * RS.chains_linear(EM.deficit_lines(t), cw, EM.b0)
        D = x if D is None else D + x
    assert np.max(np.abs(D - D_f)) <= 1e-14 * np.max(b0)


def test_option_parsing():
    import run_solve3d as RS

    with pytest.raises(SystemExit):
        RS.run_boundary(_args(e_moments=1, e_sub=4), None, None)
    with pytest.raises(SystemExit):
        RS.run_boundary(_args(e_moments=3), None, None)
