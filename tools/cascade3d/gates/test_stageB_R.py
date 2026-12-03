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
