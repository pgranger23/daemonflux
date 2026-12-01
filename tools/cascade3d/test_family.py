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


def test_member_many_equals_member():
    """The vectorised member equals the member of the present code (both on the
    same per-node arrays), with and without offsets."""
    rng = np.random.default_rng(4)
    g, nodes, Dl = _grid_dl(lambda x, y, i, s, k, n: 0 * x)
    nn = nodes["kind"].size
    Dl = {p: rng.random((nn, 36, 3, 2)) for p in Dl}
    Fst = np.stack([Dl[p] for p in range(g.n)])
    for c, phi, h, o, L in ((0.0, 30.0, 10.0, None, 0.0), (0.3, 200.0, 5.0, "up", 25.0),
                            (1.0, 0.0, 3.0, "E", 25.0)):
        a = F.member(c, phi, h, o, L, Dl, g, nodes, radius_deg=2.0, n_quad=3)
        b = F.member_many(c, phi, h, o, L, Fst, g, nodes, radius_deg=2.0, n_quad=3,
                          chunk=5)
        # summation order differs: rounding of sums of a few thousand terms
        assert np.max(np.abs(a - b)) < 1e-10


def test_smooth_tables_keep_a_cubic():
    """A field cubic in (x, y) is kept by the smoothing; the azimuth-linear lookup
    of a sky constant in azimuth equals the piecewise one."""
    g = B.LocationGrid(2.5, 10.0)
    Fd = {p: np.full((2, 3), 1 + 0.1 * g.x[p] - 0.01 * g.y[p] ** 2 + 1e-3 * g.x[p] ** 3)
          for p in range(g.n)}
    S = F.smooth_tables(Fd, g)
    assert max(np.max(np.abs(S[p] - Fd[p])) for p in Fd) < 1e-10
    gg, nodes, Dl = _grid_dl(lambda x, y, i, s, k, n: 1.0 + 0.01 * x + 0 * s + 0 * i
                             + 0 * k + 0 * n)
    Fst = np.stack([Dl[p] for p in range(gg.n)])
    a = F.member_many(0.2, 40.0, 6.0, None, 0.0, Fst, gg, nodes, radius_deg=2.0,
                      n_quad=3)
    b = F.member_many(0.2, 40.0, 6.0, None, 0.0, Fst, gg, nodes, radius_deg=2.0,
                      n_quad=3, az_interp=True)
    assert np.max(np.abs(a - b)) < 1e-12


# ------------------------------------------------ stage A, phase 1c (C3, C4)
def test_rectgrid_uniform_equals_locationgrid():
    rng = np.random.default_rng(2)
    g = B.LocationGrid((5.0, 2.5), 10.0)
    r = F.RectGrid(g.axis_x, g.axis_y)
    assert np.array_equal(r.x, g.x) and np.array_equal(r.y, g.y)
    x, y = rng.uniform(-10, 10, 400), rng.uniform(-10, 10, 400)
    i1, w1, n1 = g.weights_xy(x, y)
    i2, w2, n2 = r.weights_xy(x, y)
    assert np.array_equal(n1, n2)
    # same cells; the weights agree to rounding (other arithmetic)
    for k in range(400):
        a = dict(zip(i1[k], w1[k]))
        b = dict(zip(i2[k], w2[k]))
        for p in set(a) | set(b):
            assert abs(a.get(p, 0.0) - b.get(p, 0.0)) < 1e-12
    assert np.max(np.abs(r.cap_weights(5.0, n_quad=40) - g.cap_weights(5.0, n_quad=40))
                  ) < 1e-14
    for p in (0, 17, g.n - 1):
        assert r.node_index(g.x[p], g.y[p]) == p


def test_rectgrid_r10_bilinear_and_outside():
    ax, ay = F.r10_axes()
    r = F.RectGrid(ax, ay)
    outer = (np.abs(ay[:-1]) >= 10) & (np.abs(ay[1:]) >= 10)
    assert np.allclose(np.diff(ay)[outer], 5.0)
    assert np.allclose(np.diff(ay)[~outer], 2.5)
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-25, 25, 500), rng.uniform(-25, 25, 500)
    idx, w, ins = r.weights_xy(x, y)
    assert ins.all() and np.allclose(w.sum(1), 1, atol=1e-14, rtol=0)
    f = lambda u, v: 3 - 2 * u + 0.5 * v + 0.1 * u * v
    assert np.max(np.abs((f(r.x[idx], r.y[idx]) * w).sum(1) - f(x, y))) < 1e-11
    _i, _w, out = r.weights_xy(np.array([26.0, 0.0]), np.array([0.0, -25.5]))
    assert not out.any()


def test_rectgrid_r10_nodes_are_the_plan():
    """The nodes of R10 whose cells meet the disk of 24.76 deg, minus the nodes of
    sky/, are the node list of the plan (stageA/nodes_wide_R10.txt)."""
    import os

    p = os.path.join(os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d"),
                     "c2", "solver", "stageA", "nodes_wide_R10.txt")
    if not os.path.exists(p):
        import pytest
        pytest.skip("plan node list not available")
    ax, ay = F.r10_axes()
    need = set()
    for i in range(ax.size - 1):
        for j in range(ay.size - 1):
            cx = min(max(0.0, ax[i]), ax[i + 1])
            cy = min(max(0.0, ay[j]), ay[j + 1])
            if np.hypot(cx, cy) <= 24.76:
                need |= {(ax[a], ay[b]) for a in (i, i + 1) for b in (j, j + 1)}
    a25 = np.arange(-10, 10.01, 2.5)
    sky = {(x, y) for x in a25 for y in a25}
    sky |= {(x, y) for x in np.arange(-10, 10.01, 5)
            for y in np.arange(-10, 10.01, 1.25)}
    sky = {(round(a, 4), round(b, 4)) for a, b in sky}
    new = {(round(a, 4), round(b, 4)) for a, b in need} - sky
    plan = {tuple(round(float(v), 4) for v in ln.split(",")) for ln in open(p)
            if ln.strip()}
    assert new == plan


def test_branch_conventions_read_the_tangent_points():
    """Tables linear in x: a column's tangent node reads the mean x of the
    locations named by boundary.column_geometry (tangent "in" / "out"); a uniform
    sky gives the same member in every convention."""
    g = B.LocationGrid(2.5, 10.0)
    nodes = B.line_nodes()
    nn = nodes["kind"].size
    Fst = np.stack([np.full((nn, 36, 1), g.x[p]) for p in range(g.n)])
    rh = B.pos_from_xy(1.0, -2.0)
    h = 12.0
    psi = (np.arange(36)[:, None] + (np.arange(4)[None] + 0.5) / 4) * 10.0
    for mode in ("in", "out"):
        col = F.column_many(rh, np.array([h]), np.array([0.0]), np.array([1.0]), Fst,
                            g, nodes, tangent=mode)
        gx, _gy, _ga, absent = B.column_geometry((1.0, -2.0), h, nodes,
                                                 np.broadcast_to(psi[None],
                                                                 (nn, 36, 4)),
                                                 tangent=mode)
        ti = np.flatnonzero((nodes["kind"] == 1) & (nodes["ht_km"] < h))
        assert ti.size > 0
        ref = gx[ti].mean(axis=-1)
        assert np.max(np.abs(col[ti, :, 0] - ref)) < 1e-9
    _g, nodes2, Dl = _grid_dl(lambda x, y, i, s, k, n: 1.0 + 0.1 * i + 0 * x + 0 * s
                              + 0 * k + 0 * n)
    Fu = np.stack([Dl[p] for p in range(_g.n)])
    a = F.member_many(0.1, 30.0, 9.0, None, 0.0, Fu, _g, nodes2, radius_deg=1.0,
                      n_quad=2)
    for mode in ("in", "out"):
        b = F.member_many(0.1, 30.0, 9.0, None, 0.0, Fu, _g, nodes2, radius_deg=1.0,
                          n_quad=2, tangent=mode)
        assert np.max(np.abs(a - b)) < 1e-12
