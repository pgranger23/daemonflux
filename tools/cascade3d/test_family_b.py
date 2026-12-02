"""Tests of ``family_b.py`` and ``assemble_local.py`` (stage B, step B0; no solve).

Run: ``PYTHONDONTWRITEBYTECODE=1 taskset -c 16-19 $PY -m pytest
tools/cascade3d/test_family_b.py -q -p no:cacheprovider --basetemp=...``
"""

import os

import numpy as np
import pytest

import assemble_local as AL
import family_b as FB
import layers as LY

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
KSP = os.path.join(N3, "kernels", "mc_close", "ks_mc_pool2000_L32_losson.npz")


def test_c_of_alpha_inverts_alpha():
    for h in (0.5, 5.0, 20.0, 50.0):
        for c in (0.0, 0.03, 0.1, 0.5, 0.9, 1.0):
            a = FB.alpha_of_c(c, h)
            assert abs(FB.alpha_of_c(FB.c_of_alpha(a, h), h) - a) < 1e-9


def test_lattice_holds_every_layer_altitude():
    s, phi, h = FB.lattice_nodes(1)
    for which in ("coarse", "fine"):
        for x in AL.layer_mids(which):
            assert np.min(np.abs(h - x)) < 1e-9
    assert 0.0 in h and 15.0 in h and h.max() == 50.0
    s2, phi2, _h2 = FB.lattice_nodes(2)
    assert np.allclose(s2[::2], s) and np.allclose(phi2[::2], phi)


def test_members_as_written():
    tr, ho = FB.members_full()
    assert len(tr) == 931 and len(ho) == 228


@pytest.fixture(scope="module")
def ks():
    if not os.path.exists(KSP):
        pytest.skip("kernel set not available")
    import kernelset as K
    return K.KernelSet.load(KSP)


def test_assembly_with_one_vector_is_the_uniform_cells(ks):
    """One solved vector whose coefficient is its scale everywhere: the node-local
    assembly (coarse and fine layers, and uniform at 15 km) equals the cells of the
    unsplit response (assemble3d.azimuth_table and azimuth_cells) to 1e-12."""
    import assemble3d as A3

    rng = np.random.default_rng(3)
    mu0 = np.unique(np.concatenate([[0.0], np.linspace(0.02, 1.0, 57)]))
    nE = ks.e_bins.size - 1
    I0 = rng.uniform(1, 2, (nE, 4, mu0.size)) * 1e-3
    tl = [(0, "c")] + [(m, p) for m in range(1, 9) for p in "cs"]
    K = (len(LY.FINE_KM) - 1) * LY.N_BRANCH
    dIL = rng.normal(size=(K, len(tl), nE, 4, mu0.size)) * 1e-6
    scale = 2.7
    s, phi, h = FB.lattice_nodes(1)
    U = np.full((s.size, phi.size, h.size, 1), scale)
    lat = (s, phi, h, U)
    ref = A3.azimuth_cells(mu0, A3.azimuth_table(I0, dIL.sum(0), tl), ks)
    solves = [(0, scale, tl, dIL)]
    for which, uh in (("coarse", None), ("fine", None), ("coarse", 15.0)):
        c = AL.cells(I0, mu0, solves, lat, ks, 1, which=which, uniform_h=uh)
        assert np.max(np.abs(c / ref - 1)) < 1e-12


def test_members_on_plan_a_grid_with_sky_only(tmp_path, monkeypatch):
    """With only the tables of sky/ (sky_wide/ not read): a member that stays inside
    +-10 deg equals the same member on the inner grid A; one that reaches beyond
    (a node at 50 km of a horizontal line) stops on the missing tables."""
    import boundary as B
    import family as F

    if not os.path.exists(os.path.join(FB.SKY, "sky_h0_x+00.0_y+00.0.npz")):
        pytest.skip("tables not available")
    monkeypatch.setattr(FB, "SKY_WIDE", str(tmp_path / "none"))
    g = FB.grid_a()
    Fst, paths = FB.forb_stack(g)
    assert len(paths) == 45 and np.isnan(Fst[g.node_index(25.0, 25.0)]).all()
    nodes = B.line_nodes()
    m = FB.member((1.0, 0.0, 0.0, None, 0.0), Fst, g, nodes)
    gi = B.LocationGrid((5.0, 2.5), 10.0)
    Fi = np.stack([Fst[g.node_index(gi.x[p], gi.y[p])] for p in range(gi.n)])
    ref = F.member_many(1.0, 0.0, 0.0, None, 0.0, Fi, gi, nodes, radius_deg=10.0,
                        n_quad=FB.NQUAD)
    assert np.max(np.abs(m - ref)) < 1e-12
    with pytest.raises(SystemExit):
        FB.member((0.0, 0.0, 50.0, None, 0.0), Fst, g, nodes)
