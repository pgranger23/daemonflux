"""Tests of ``layers.py`` and of the option ``--layers`` of ``gates/run_resid_solve.py``
(stage B, step B0; no solve: emissivities are drawn, the solver is a stub).

Run: ``PYTHONDONTWRITEBYTECODE=1 taskset -c 16-19 $PY -m pytest
tools/cascade3d/test_layers.py -q -p no:cacheprovider --basetemp=...``
"""

import argparse
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates"))
import layers as LY  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
KSP = os.path.join(N3, "kernels", "mc_close", "ks_mc_pool2000_L32_losson.npz")


@pytest.fixture(scope="module")
def small():
    import grid
    import kernelset as K
    import rays
    import solver3d as S3

    if not os.path.exists(KSP):
        pytest.skip("kernel set not available")
    atm = grid.CorsikaAtmosphere(r_e=6371e5)
    lev = grid.make_levels(atm, spec=((50.0, 5.0), (70.0, 10.0), (np.inf, 20.0)))
    fam = grid.LineFamily(np.array([1.0, 0.6, 0.3, 0.12, 0.05]), lev[:-1][::2],
                          r_e=6371e5)
    ry = rays.Rays(atm, lev, fam, n_sub=2, dX_max=50.0)
    ks = K.KernelSet.load(KSP)
    sv = S3.ModeSolver(ry, ks, guard=S3.GUARD_PROTOTYPE)
    rng = np.random.default_rng(5)
    nE, nSk = ks.e_bins.size - 1, 4
    emis = rng.uniform(0.5, 2.0, (nE, nSk, ry.N)) * 1e-6
    d_emis = rng.normal(size=(3, nE, nSk, ry.N)) * 1e-8
    return ry, ks, sv, emis, d_emis


def test_coarse_layers_are_pairs_of_fine():
    c = LY.coarse_of_fine()
    assert c[0] == 0 and c[-1] == len(LY.COARSE_KM) - 2
    counts = np.bincount(c)
    assert np.all(counts[:-1] == 2) and counts[-1] == 1     # the top is not split


def test_layers_sum_to_the_unsplit_response(small):
    """The sum over layers and branches equals solver3d.sink_tangent to 1e-12; one
    mask that holds every segment gives it too (bit for bit or to rounding)."""
    import solver3d as S3

    ry, ks, sv, emis, d_emis = small
    nodes, _mu0 = S3.ground_table_nodes(ry)
    _I, dI = S3.sink_tangent(sv, emis, d_emis)
    dI = np.asarray(dI)[:, :, :, nodes]
    m = LY.masks(ry, LY.FINE_KM)
    assert np.allclose(m.sum(0)[:-1], 1.0) and m[:, -1].sum() == 0
    L = LY.sink_tangent_layered(sv, emis, d_emis, m, nodes)
    scale = np.abs(dI).max()
    assert np.max(np.abs(L.sum(0) - dI)) <= 1e-12 * scale
    one = LY.sink_tangent_layered(sv, emis, d_emis, np.ones((1, m.shape[1])),
                                  nodes)
    assert np.max(np.abs(one[0] - dI)) <= 1e-13 * scale
    # the ground nodes see no outgoing branch
    nl = len(LY.FINE_KM) - 1
    out = L.reshape(nl, LY.N_BRANCH, *L.shape[1:])[:, 1]
    assert np.max(np.abs(out)) <= 1e-13 * scale


class _StubTS:
    def __init__(self, sv, rays, ks, emis, d_emis):
        self.sv, self.rays, self.ks = sv, rays, ks
        self._emis, self._d = emis, d_emis

    def solve(self, dtop_c, ms, params=None, top_c=None, verbose=False):
        B = dtop_c.shape[0]
        return {"emis": self._emis, "d_emis": self._d[:B],
                "F_ground": np.ones((2, 3, 4)), "res": np.zeros(2),
                "up_res": np.zeros(1), "d_F_ground": np.ones((B, 2, 3, 4)),
                "d_res": np.zeros((B, 2)), "d_up_res": np.zeros((B, 1)),
                "timing": {"cpu_s": 0.0}}


def test_option_leaves_every_other_output_bit_for_bit(small, tmp_path, monkeypatch):
    """run_resid_solve without --layers writes the keys it wrote before; with it
    the same arrays bit for bit plus dI_layers."""
    import assemble3d as A3
    import g2_7
    import run_resid_solve as RR
    import solver3d as S3

    ry, ks, sv, emis, d_emis = small
    monkeypatch.setattr(g2_7, "build_geometry", lambda: (ry, ks, "x" * 64))
    monkeypatch.setattr(S3, "TangentSolver",
                        lambda r, k, guard=None, **kw: _StubTS(sv, r, k, emis,
                                                               d_emis))
    nl = ry.Nl
    D = np.random.default_rng(1).normal(size=(nl, 36, ks.e_bins.size - 1, 2)) * 1e-9
    f = tmp_path / "d.npz"
    np.savez(f, Dc=D)
    out = {}
    for name, lay in (("plain", False), ("layered", True)):
        a = argparse.Namespace(outdir=str(tmp_path / name), deficit_file=str(f),
                               orders="0c,1c,1s", batch=3, tag="b1", layers=lay)
        RR.cmd_run(a)
        out[name] = dict(np.load(tmp_path / name / "tangents_b1.npz"))
    p, q = out["plain"], out["layered"]
    assert "dI_layers" not in p and "dI_layers" in q
    for k in p:
        if k == "cost_json":
            continue
        assert np.array_equal(p[k], q[k]), k
    assert np.max(np.abs(q["dI_layers"].sum(0) - p["dI"])) <= 1e-12 * np.abs(
        p["dI"]).max()
    assert json.loads(str(q["cost_json"]))["boundary"]["layers"] is True
    assert "layers" not in json.loads(str(p["cost_json"]))["boundary"]
    del A3
