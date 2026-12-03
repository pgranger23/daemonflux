"""Tests of order R (stage B; no solve): the interpolations of the lattice, the offset
lattice's points and its rule below the ground, and the read of the offset lattice.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_stageB_R.py
-q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import lattice_interp as LI  # noqa: E402
import lattice_offset as LO  # noqa: E402

B7 = os.path.join(os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d"),
                  "c2", "solver", "stageB", "b7")


def toy_lattice(fs, fp):
    s = np.linspace(0.0, 1.0, 11)
    phi = np.arange(24) * 15.0
    h = np.array([5.0, 17.0])
    U = np.zeros((s.size, phi.size, h.size, 2))
    for i, x in enumerate(s):
        for j, p in enumerate(phi):
            U[i, j, :, 0] = fs(x) + fp(p)
            U[i, j, :, 1] = fs(x) * fp(p)
    return s, phi, h, U


def test_interpolations_exact_where_they_should_be():
    lin = toy_lattice(lambda x: 2 * x + 1, lambda p: 0.0)
    for f in (LI.bilinear, LI.catmull_rom):
        for sq in (0.03, 0.47, 0.95):
            assert f(lin, sq, 33.0, 0)[0] == pytest.approx(2 * sq + 1, abs=1e-12)
    quad = toy_lattice(lambda x: x * x, lambda p: 0.0)
    for sq in (0.25, 0.47, 0.73):                  # interior: cubic is exact
        assert LI.catmull_rom(quad, sq, 0.0, 0)[0] == pytest.approx(sq * sq,
                                                                   abs=1e-12)
    assert abs(LI.bilinear(quad, 0.25, 0.0, 0)[0] - 0.0625) > 1e-4
    per = toy_lattice(lambda x: 0.0, lambda p: np.cos(np.radians(p)))
    a = LI.catmull_rom(per, 0.5, 352.5, 0)[0]
    b = LI.catmull_rom(per, 0.5, -7.5, 0)[0]
    assert a == b and a == pytest.approx(np.cos(np.radians(7.5)), abs=2e-4)
    u = LI.coef(per, [17.0], "catmull_rom")
    assert u(0, 0.5, 352.5)[0] == a
    with pytest.raises(SystemExit):
        LI.coef(per, [16.0])


def test_offset_points_and_below_ground():
    pts, s, phi, h = LO.points()
    assert len(pts) == 6 * s.size * phi.size * h.size == 19008
    assert h.size == 12
    assert LO.feasible_L(0.05, 0.0, 0.5, "E", 25.0) == 25.0
    Ld = LO.feasible_L(0.05, 0.0, 0.5, "down", 25.0)
    assert 0.0 < Ld < 25.0
    assert LO.feasible_L(0.05, 0.0, 0.5, "down", Ld) == Ld
    assert LO.feasible_L(0.9, 0.0, 30.0, "down", 25.0) == 25.0


def test_slope_rule_is_the_identity_where_nothing_is_below():
    rng = np.random.default_rng(1)
    up, dn = rng.normal(size=(2, 5, 3))
    L = 25.0
    eff = up - 2.0 * (up - dn) * L / (L + np.full((5, 1), L))
    assert np.allclose(eff, dn, atol=1e-15)
    Lp = np.array([[25.0], [10.0], [25.0], [5.0], [25.0]])
    eff = up - 2.0 * (up - dn) * L / (L + Lp)
    hd = 0.5 * (up - eff)
    assert np.allclose(hd, (up - dn) * L / (L + Lp))


@pytest.mark.skipif(not os.path.exists(os.path.join(B7, "lattice_off_part09of10.npz")),
                    reason="no offset lattice")
def test_offset_lattice_complete():
    lats, Lu = LO.load(B7)
    assert set(lats) == set(LO.DIRS)
    for o in ("E", "W", "N", "S", "up"):
        assert np.all(Lu[o] == 25.0)
    assert int((Lu["down"] < 25.0).sum()) == 312
    mem, _ = LO.load(B7, base="member")
    assert np.all(np.isfinite(mem["E"][3]))


B7V = B7 + "v"
HAVE_V = os.path.exists(os.path.join(B7V, "lattice_offv_part00of01.npz"))


def test_vertical_member():
    assert LO.vertical_member(30.0, 8.0, "up", 25.0) == (1.0, 30.0, 33.0, None, 0.0)
    assert LO.vertical_member(30.0, 8.0, "down", 8.0) == (1.0, 30.0, 0.0, None, 0.0)
    with pytest.raises(ValueError):
        LO.vertical_member(0.0, 8.0, "down", 9.0)
    with pytest.raises(ValueError):
        LO.vertical_member(0.0, 8.0, "E", 9.0)
    pts, s, phi, h = LO.vertical_points()
    assert len(pts) == 2 * phi.size * h.size == 576 and all(p[1] == 0 for p in pts)


@pytest.mark.skipif(not HAVE_V, reason="no rebuilt vertical points")
def test_vertical_node_after_the_fix():
    import family_b as FB

    lats, Lu = LO.load(B7, base="member")
    # (1) at s = 0 no coefficient depends on phi, in every direction
    for o in LO.DIRS:
        U = lats[o][3][0]                                  # (phi, h, n)
        spread = np.abs(U - U[:1]).max()
        assert spread <= 1e-12 * max(1.0, np.abs(U).max()), (o, spread)
    # (2) moved up = the unmoved member built at h + L (registered lattice nodes)
    reg = FB.load_lattice(FB.B3, 1, "member")
    h = lats["up"][2]
    for k, hk in enumerate(h):
        kk = np.flatnonzero(np.abs(reg[2] - (hk + LO.L_KM)) < 1e-9)
        if kk.size:
            assert np.allclose(lats["up"][3][0, :, k], reg[3][0, :, kk[0]],
                               rtol=0, atol=1e-12)
    # (3) the up-down half-sum at s = 0 is of the size at the other nodes
    kk = [int(np.argmin(np.abs(reg[2] - x))) for x in h]
    base = reg[3][:, :, kk, :7]
    hs = 0.5 * (lats["up"][3][..., :7] + lats["down"][3][..., :7]) - base
    below = Lu["down"] < LO.L_KM
    hs[below] = np.nan                                     # L' < L: not a half-sum
    norm = np.sqrt(np.nanmean(np.sum(hs ** 2, axis=-1), axis=(1, 2)))   # per s
    # before the fix 10.5 at s = 0 against 0.011-0.016 elsewhere (manager's check);
    # after it the half-sum at s = 0 is of second order: on the vertical the whole
    # move is a change of altitude (L), elsewhere only L cos Z, so ½ L² ∂²u is
    # largest there (measured 0.054 against at most 0.016)
    assert norm[0] < 0.1 and norm[0] <= 5 * np.nanmax(norm[1:]), norm
