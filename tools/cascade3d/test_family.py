"""Tests of ``family.py`` (stage A, G2.11; synthetic, no table, no solve).

Run: ``taskset -c 4-7 $PY -m pytest tools/cascade3d/test_family.py -q``
"""

import numpy as np

import boundary as B
import family as F


def _grid_dl(f):
    """deficit_lines-like arrays (nn, 36, 3, 2) on the 2.5-deg grid: f(x, y, i, s)."""
    g = B.LocationGrid(2.5, 10.0)
    nodes = B.line_nodes()
    nn = nodes["kind"].size
    i = np.arange(nn)[:, None, None, None]
    s = np.arange(36)[None, :, None, None]
    k = np.arange(3)[None, None, :, None]
    x = np.arange(2)[None, None, None, :]
    return g, nodes, {p: np.broadcast_to(f(g.x[p], g.y[p], i, s, k, x),
                                         (nn, 36, 3, 2)).astype(float)
                      for p in range(g.n)}


def test_pod_rank_three_and_full_basis():
    """D = a + b x + c y over many points: rank 3, residual below 1e-12; the
    full basis gives every training member back to round-off."""
    rng = np.random.default_rng(1)
    a, b, c = rng.normal(size=(3, 500))
    xy = rng.uniform(-5, 5, (40, 2))
    X = a[None] + xy[:, :1] * b[None] + xy[:, 1:] * c[None]
    U, s = F.pod(X)
    assert s[3] < 1e-12 * s[0]
    Y = a[None] + rng.uniform(-5, 5, (7, 1)) * b + rng.uniform(-5, 5, (7, 1)) * c
    r, worst = F.rank_for(U, Y, 1e-12)
    assert r == 3 and worst[3] < 1e-12
    Z = rng.normal(size=(12, 30))
    U2, _s = F.pod(Z)
    assert F.residual_max(U2, Z, 12) < 1e-12


def test_uniform_sky_member_is_the_sky():
    """Tables equal everywhere and independent of azimuth: every member, at every
    altitude and offset, is that deficit (round-off)."""
    g, nodes, Dl = _grid_dl(lambda x, y, i, s, k, n: 1.0 + 0.1 * i + 0.01 * k + n
                            + 0 * s + 0 * x)
    ref = Dl[0]
    for c, phi, h, o, L in ((0.0, 30.0, 15.0, None, 0.0), (0.3, 200.0, 5.0, "E", 25.0),
                            (0.1, 100.0, 10.0, "up", 50.0)):
        M = F.member(c, phi, h, o, L, Dl, g, nodes, radius_deg=1.0, n_quad=2)
        assert np.max(np.abs(M - ref)) < 1e-12


def test_offsets_geometry():
    """East: same altitude, the angle L / (R + h); up the line of sight: higher by
    L cos Z_h, down: lower; the line keeps its direction (rotation small, zero for
    an azimuth along a meridian at the site)."""
    rh = B.pos_from_xy(0.0, 0.0)[0]
    h, L = 20.0, 25.0
    p, h2, rot = F.offset_point(rh, h, 90.0, 0.5, "E", L)
    ang = np.degrees(np.arccos(np.clip(p @ rh, -1, 1)))
    assert h2 == h and abs(ang - np.degrees(L / (F.R_E_KM + h))) < 1e-9
    zh = np.arcsin(np.sqrt(1 - 0.25) * F.R_E_KM / (F.R_E_KM + h))
    pu, hu, ru = F.offset_point(rh, h, 0.0, 0.5, "up", L)
    pd, hd, rd = F.offset_point(rh, h, 0.0, 0.5, "down", L)
    assert abs((hu - h) - L * np.cos(zh)) < 0.05
    assert abs((h - hd) - L * np.cos(zh)) < 0.05
    assert abs(ru) < 1e-9 and abs(rd) < 1e-9       # along the meridian
    # up: the point lies towards the arrival azimuth (north)
    assert B.xy_of(pu[None])[1][0] > 0 > B.xy_of(pd[None])[1][0]


def test_frame_transport_sign():
    """The transported frame against the local one: rho = fwd - bearing, the sign of
    shift_cells.frame_rotation_deg (east of the site at the latitude of Kamioka:
    rho > 0 for the bearing 90)."""
    rh = B.pos_from_xy(0.0, 0.0)[0]
    _p, fwd = B.geodesic(rh, 90.0, 4.0)
    assert F.transport_rotation_deg(90.0, fwd) > 0
