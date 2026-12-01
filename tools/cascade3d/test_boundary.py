"""Tests of ``boundary.py`` (cascade3d C2, WP 2.1).

Run: ``taskset -c 0-3 $PY -m pytest tools/cascade3d/test_boundary.py -q``
"""

import os

import numpy as np
import pytest

import boundary as B

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
KS = os.path.join(N3, "kernels", "mc_close", "ks_mc_pool2000_L32_losson.npz")


def mock_verdict(r, u, R):
    """Deterministic stand-in for ``cutoff.trace_gated``: the dipole Stoermer
    cutoff of the state (``cutoff.stoermer_gv``)."""
    import cutoff

    rc = cutoff.stoermer_gv(np.atleast_2d(r), np.atleast_2d(u))
    return np.asarray(R) > rc, 0


# ------------------------------------------------------------------ geometry
def test_entry_geometry_ground_lines():
    """Entry radius, central angle and injection mu against the analytic line."""
    R, Ri = B.R_EARTH_CM, B.R_INJ_CM
    rh = B.pos_from_xy(3.0, -4.0)[0]
    cz = np.array([1.0, 0.75, 0.5, 0.25, 0.05])
    nodes = {"kind": np.zeros(5, int), "cosz": cz, "ht_km": np.zeros(5)}
    az = np.array([[0.0, 90.0, 200.0]] * 5)
    r, u, never = B.chain_entry_states(rh, nodes, az)
    assert not never.any()
    rad = np.linalg.norm(r, axis=-1)
    assert np.max(np.abs(rad / Ri - 1)) < 1e-12
    b = R * np.sqrt(1 - cz ** 2)
    mu_inj = -np.einsum("ijk,ijk->ij", u, r) / rad
    assert np.max(np.abs(mu_inj - np.sqrt(1 - (b / Ri) ** 2)[:, None])) < 1e-12
    ang = np.degrees(np.arccos(np.clip(np.einsum("ijk,k->ij", r, rh) / rad, -1, 1)))
    ang_exp = np.degrees(np.arctan2(-R * cz, b) - np.arctan2(-np.sqrt(Ri ** 2 - b ** 2),
                                                             b))
    assert np.max(np.abs(ang - ang_exp[:, None])) < 1e-6
    # the design's number: cos Z 0.05 enters 7.6 deg from P with mu 0.182
    assert abs(ang[-1, 0] - 7.615) < 1e-3 and abs(mu_inj[-1, 0] - 0.1819) < 1e-4
    # arrival azimuth: the horizontal part of -u points to the azimuth
    up, north, east = (v[0] for v in B.local_frame(rh[None]))
    a = np.degrees(np.arctan2(-u[2] @ east, -u[2] @ north)) % 360
    assert np.max(np.abs(a - az[2])) < 1e-9


def test_entry_geometry_tangent_lines():
    R, Ri = B.R_EARTH_CM, B.R_INJ_CM
    ht = np.array([0.0, 15.0, 99.0, 100.0, 110.0])
    nodes = {"kind": np.ones(5, int), "cosz": np.zeros(5), "ht_km": ht}
    r, u, never = B.chain_entry_states(B.pos_from_xy(0, 0)[0], nodes,
                                       np.full((5, 2), 45.0))
    assert never.tolist() == [[False] * 2] * 3 + [[True] * 2] * 2
    ok = ~never[:, 0]
    rad = np.linalg.norm(r[ok, 0], axis=-1)
    mu = -np.einsum("ij,ij->i", u[ok, 0], r[ok, 0]) / rad
    assert np.max(np.abs(mu - np.sqrt(1 - ((R + ht[ok] * 1e5) / Ri) ** 2))) < 1e-12


def test_chain_weights_and_never():
    import grid
    import rays

    atm = grid.CorsikaAtmosphere(r_e=B.R_EARTH_CM)
    lev = grid.make_levels(atm, spec=((50.0, 5.0), (70.0, 10.0), (np.inf, 15.0)))
    mu0 = np.array([1.0, 0.5, 0.33, 0.05, 0.02])
    fam = grid.LineFamily(mu0, lev[:-1], r_e=B.R_EARTH_CM)
    r = rays.Rays(atm, lev, fam, n_sub=1, dX_max=1e9)
    nodes = B.line_nodes()
    i0, i1, w0, w1, never = B.chain_weights(r, nodes)
    assert np.allclose(w0 + w1, 1.0)
    kind, cz, ht = nodes["kind"], nodes["cosz"], nodes["ht_km"]
    for j in range(r.Nl):
        if r.line_kind[j] == 0:
            z = np.degrees(np.arcsin(r.line_b[j] / r.r_e))
            zz = np.where(kind == 0, np.degrees(np.arccos(np.clip(cz, -1, 1))),
                          np.where(ht == 0, 90.0, np.nan))
            assert abs(w0[j] * zz[i0[j]] + w1[j] * zz[i1[j]] - z) < 1e-9
            assert not never[j]
        else:
            h = (r.line_b[j] - r.r_e) / 1e5
            assert never[j] == (h >= 100.0 - 1e-5)
            if 0 <= h <= 99:
                assert abs(w0[j] * ht[i0[j]] + w1[j] * ht[i1[j]] - h) < 1e-6
    # cos Z 0.5 is a node: weight one on it
    j = int(np.flatnonzero(np.isclose(r.ground_mu0, 0.5))[0])
    k = r.ground_line[j]
    sel = i0[k] if w0[k] > 0.5 else i1[k]
    assert np.isclose(cz[sel], 0.5) and max(w0[k], w1[k]) > 1 - 1e-12


# ------------------------------------------------------------- group weights
@pytest.fixture(scope="module")
def ks():
    if not os.path.exists(KS):
        pytest.skip("kernel set not available")
    import kernelset as K
    return K.KernelSet.load(KS)


def test_group_weights_reproduce_phi_top(ks):
    """Sum over groups and rungs = 1; the group sums give phi_top (bin 17 carries
    the interacting fraction f_prim of rule M3)."""
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    tot = gw.C.sum(-1) + gw.above
    assert np.max(np.abs(tot[gw.has_flux] - 1)) < 1e-14
    assert np.array_equal(gw.has_flux, b0 > 0)
    turn = ks.meta["turn_on"]["species"]
    fp = np.array([turn["p+"]["f_prim"], turn["n0"]["f_prim"]])
    ratio = np.where(b0 > 0, gw.flux / np.where(b0 > 0, b0, 1), 1.0)
    k17 = turn["p+"]["k"]
    others = np.delete(ratio, k17, axis=1)
    assert np.max(np.abs(others - 1)) < 1e-6
    assert np.max(np.abs(ratio[:, k17] * fp - 1)) < 1e-6
    # neutrons come from A/Z ~ 2 groups only: none below 2 x 1.696 GV (rungs 0-4,
    # whose upper edges are below 3.39 GV)
    assert np.all(gw.edges[1:6] < 3.39) and np.all(gw.C[1, :, :5] == 0)
    assert np.any(gw.C[0, :, :5] > 0)


def test_unit_transmission_gives_zero_deficit(ks):
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    d = B.SkyTable.states((0.0, 0.0), seed=4)
    d["allowed"] = np.ones(d["az"].shape, bool)
    tab = B.SkyTable(d)
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    D = B.deficit_lines(tab, gw, b0)
    assert np.all(D == 0.0)
    d["allowed"][:] = False
    D = B.deficit_lines(B.SkyTable(d), gw, b0)
    # all forbidden below 60 GV: the deficit is B0 minus the part above 60 GV
    assert np.allclose(D[0, 0], (b0 * (1 - gw.above)).T, rtol=1e-12, atol=0)
    assert np.all(D <= b0.T[None, None])
    gwh = B.GroupWeights(ks.e_bins, "H3A")
    assert np.max(np.abs((gwh.C.sum(-1) + gwh.above)[gwh.has_flux] - 1)) < 1e-14


# ------------------------------------------------------------------- orders
def test_fourier_round_trip_and_sinc():
    rng = np.random.default_rng(1)
    V = rng.random((3, 36, 4))
    c, s = B.fourier_sectors(V, 18, axis=1)
    assert np.max(np.abs(B.synth_sectors(c, s, 36, axis=1) - V)) < 1e-12
    # a known function: sector means of cos(m phi), sin(m phi) give the orders back
    ed = np.linspace(0, 360, 37)
    Cb, Sb = B.bin_mean_basis(12, ed)
    for m in (0, 1, 5, 12):
        cc, ss = B.fourier_sectors(Cb[:, m][None], 12, axis=1)
        e = np.zeros(13)
        e[m] = 1
        assert np.max(np.abs(cc[0] - e)) < 1e-12 and np.max(np.abs(ss[0])) < 1e-12
        if m:
            cc, ss = B.fourier_sectors(Sb[:, m][None], 12, axis=1)
            assert np.max(np.abs(ss[0] - e)) < 1e-12 and np.max(np.abs(cc[0])) < 1e-12


def test_rotation_by_30_degrees_rotates_orders():
    """Sky rotated by 30 deg (three sectors): (c, s) of order m rotate by 30 m."""
    rng = np.random.default_rng(2)
    V = rng.random((5, 36))
    c, s = B.fourier_sectors(V, 12, axis=1)
    c2, s2 = B.fourier_sectors(np.roll(V, 3, axis=1), 12, axis=1)
    a = np.radians(30.0) * np.arange(13)
    assert np.max(np.abs(c2 - (c * np.cos(a) - s * np.sin(a)))) < 1e-12
    assert np.max(np.abs(s2 - (c * np.sin(a) + s * np.cos(a)))) < 1e-12
    # 30-deg bins: the bin means of the rotated function are the old ones moved by one
    Cb, Sb = B.bin_mean_basis(12, np.linspace(0, 360, 13))
    old = c @ Cb.T + s @ Sb.T
    new = c2 @ Cb.T + s2 @ Sb.T
    assert np.max(np.abs(new - np.roll(old, 1, axis=1))) < 1e-12


# ------------------------------------------------------------- location grid
def test_location_grid():
    g = B.LocationGrid(5.0, 10.0)
    assert g.n == 25 and g.node_index(0, 0) == 12
    assert np.allclose(g.positions()[12], B.site_frame()[0])
    x, y = B.xy_of(g.positions())
    assert np.allclose(x, g.x) and np.allclose(y, g.y)
    idx, w, inside = g.weights_xy(np.array([1.0, -7.5, 10.0]), np.array([2.0, 3.0,
                                                                          -10.0]))
    assert inside.all() and np.allclose(w.sum(1), 1)
    pts = (g.x[idx] * w).sum(1), (g.y[idx] * w).sum(1)
    assert np.allclose(pts[0], [1.0, -7.5, 10.0]) and np.allclose(pts[1], [2, 3, -10])
    W = g.cap_weights(10.0, n_quad=60)
    assert abs(W.sum() - 1) < 1e-12 and W[12] == W.max()
    Wg = W.reshape(5, 5)
    assert np.allclose(Wg, Wg[::-1]) and np.allclose(Wg, Wg[:, ::-1])
    g2 = B.LocationGrid(2.5, 10.0)
    assert g2.n == 81 and np.allclose(g2.cap_weights(10, 60).sum(), 1)


# ------------------------------------------------------- table build and G2.0
def test_build_resume_and_no_overwrite(tmp_path):
    p = str(tmp_path / "t.npz")
    t = B.SkyTable.build(p, (5.0, 0.0), seed=7, min_chunk=8000,
                         verdict="test_boundary.mock_verdict", log=lambda s: None)
    assert np.array_equal(t.allowed, (t.R > _stoermer(t)) & ~t.never_state)
    with pytest.raises(FileExistsError):
        B.SkyTable.build(p, (5.0, 0.0), seed=7, verdict="test_boundary.mock_verdict")
    os.remove(p)
    msgs = []
    t2 = B.SkyTable.build(p, (5.0, 0.0), seed=7, min_chunk=8000,
                          verdict="test_boundary.mock_verdict", log=msgs.append)
    assert all("resumed" in m for m in msgs) and len(msgs) >= 2
    assert np.array_equal(t2.allowed, t.allowed)


def _stoermer(t):
    import cutoff

    r = t.r_inj.reshape(-1, 3)
    u = t.u.reshape(-1, 3)
    out = np.full(r.shape[0], np.inf)
    ok = ~t.never_state.ravel()
    out[ok] = cutoff.stoermer_gv(r[ok], u[ok])
    return out.reshape(t.R.shape)


@pytest.fixture(scope="module")
def mock_tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("sky")
    g = B.LocationGrid(5.0, 10.0)
    tabs = {}
    for i in range(g.n):
        p = str(d / f"t{i}.npz")
        tabs[i] = B.SkyTable.build(p, (g.x[i], g.y[i]), seed=100 + i,
                                   verdict="test_boundary.mock_verdict",
                                   log=lambda s: None)
    return g, tabs


def test_g20_harness_exact_states(mock_tables):
    """A state of a table (location node, line node, its azimuth and rigidity) gets
    exactly that table's verdict."""
    g, tabs = mock_tables
    t = tabs[g.node_index(5.0, -5.0)]
    rng = np.random.default_rng(5)
    nn, ns, nr = t.allowed.shape
    ii = rng.integers(0, nn, 60)
    jj = rng.integers(0, ns, 60)
    kk = rng.integers(0, nr - 1, 60)
    keep = ~t.never_state[ii, jj, kk]
    ii, jj, kk = ii[keep], jj[keep], kk[keep]
    T, cov, hit = B.sky_transmission(t.r_inj[ii, jj, kk], t.u[ii, jj, kk],
                                     t.R[ii, jj, kk], tabs, g)
    assert cov.all()
    assert np.max(np.abs(T - t.allowed[ii, jj, kk])) < 1e-12


def test_g20_harness_200_states(mock_tables):
    """200 covered states of the reference draw: sky transmission against the
    direct verdict of the same (mock) cutoff.  The class means agree; most states
    agree individually (they differ only near the cutoff edge)."""
    import cutoff

    g, tabs = mock_tables
    st = cutoff.sample_test_states(11, 6000)
    sel = st["R"] < 60.0
    r, u, R = st["r_cm"][sel], st["u"][sel], st["R"][sel]
    T, cov, hit = B.sky_transmission(r, u, R, tabs, g)
    r, u, R, T, hit = r[cov][:200], u[cov][:200], R[cov][:200], T[cov][:200], hit[
        cov][:200]
    assert r.shape[0] == 200 and (~hit).sum() > 0
    direct = mock_verdict(r, u, R)[0].astype(float)
    assert abs(T.mean() - direct.mean()) < 0.03
    assert np.mean(np.abs(T - direct) < 0.5) > 0.9


# --------------------------------------------- location grid, spacing per axis
WREF = os.path.join(N3, "c2", "solver", "grid_ref", "weights_before_d7ede51.npz")


def test_isotropic_grid_bit_identical_to_before():
    """With one spacing the class gives the nodes, point weights and cap weights it
    gave before it took one spacing per axis (stored from the code of d7ede51)."""
    if not os.path.exists(WREF):
        pytest.skip("reference weights not available")
    d = np.load(WREF)
    for s in (5.0, 2.5):
        k = str(s).replace(".", "p")
        g = B.LocationGrid(s, 10.0)
        idx, w, ins = g.weights_xy(d["x"], d["y"])
        assert np.array_equal(idx, d["idx_" + k]) and np.array_equal(w, d["w_" + k])
        assert np.array_equal(ins, d["in_" + k])
        assert np.array_equal(g.x, d["nx_" + k]) and np.array_equal(g.y, d["ny_" + k])
        for c in (10, 5):
            assert np.array_equal(g.cap_weights(float(c)), d[f"cap{c}_" + k])
        assert np.array_equal(g.cap_weights(10.0, n_quad=60), d["cap10q60_" + k])
        assert np.array_equal(B.LocationGrid((s, s), (10.0, 10.0)).cap_weights(10.0),
                              d["cap10_" + k])


def test_anisotropic_grid_weights():
    """Grid A (5 x 2.5) and grid B (5 x 1.25): node counts, partition of unity,
    exactness for functions bilinear in x and y, node_index, A inside B."""
    ga, gb = B.LocationGrid((5.0, 2.5)), B.LocationGrid((5.0, 1.25))
    assert ga.n == 45 and gb.n == 85 and gb.label() == "5x1.25"
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-10, 10, 500), rng.uniform(-10, 10, 500)
    x[:4], y[:4] = [-10, 10, 0, 5], [-10, 10, 1.25, -8.75]
    for g in (ga, gb):
        idx, w, ins = g.weights_xy(x, y)
        assert ins.all() and np.allclose(w.sum(1), 1, atol=1e-14, rtol=0)
        for f in (lambda u, v: 1 + 0 * u, lambda u, v: u, lambda u, v: v,
                  lambda u, v: 3 - 2 * u + 0.5 * v + 0.1 * u * v):
            assert np.max(np.abs((f(g.x[idx], g.y[idx]) * w).sum(1) - f(x, y))) < 1e-12
        for p in range(g.n):
            assert g.node_index(g.x[p], g.y[p]) == p
        _i, _w, out = g.weights_xy(np.array([10.5, 0]), np.array([0, -10.2]))
        assert not out.any()
    for p in range(ga.n):
        q = gb.node_index(ga.x[p], ga.y[p])
        assert ga.x[p] == gb.x[q] and ga.y[p] == gb.y[q]
    assert np.allclose(ga.positions(), gb.positions()[[gb.node_index(a, b) for a, b in
                                                        zip(ga.x, ga.y)]])


@pytest.mark.parametrize("cap", [10.0, 5.0])
def test_anisotropic_cap_weights(cap):
    """Cap weights of grids A and B: sum to one, mirror symmetric in x and in y,
    centred, zero outside the cap and its border cells; the cap mean of a function
    linear in x and y is exact on both grids."""
    for g in (B.LocationGrid((5.0, 2.5)), B.LocationGrid((5.0, 1.25))):
        W = g.cap_weights(cap)
        assert abs(W.sum() - 1) < 1e-12 and np.all(W >= 0)
        Wg = W.reshape(g.axis_x.size, g.axis_y.size)
        assert np.allclose(Wg, Wg[::-1], rtol=1e-12, atol=1e-15)
        assert np.allclose(Wg, Wg[:, ::-1], rtol=1e-12, atol=1e-15)
        assert abs(W @ g.x) < 1e-12 and abs(W @ g.y) < 1e-12
        far = (np.abs(g.x) > cap + g.spacing_xy[0]) | (np.abs(g.y) > cap +
                                                        g.spacing_xy[1])
        assert np.all(W[far] == 0)
        assert abs(W @ (2 + g.x - 3 * g.y) - 2) < 1e-12


def test_grid_b_names_and_xy_check(tmp_path):
    """table_path stays as it was (one decimal): the names of grid B are unique and
    those of the 2.5-deg grid unchanged; check_table refuses a table whose stored
    coordinates are not the node's."""
    gb, g25 = B.LocationGrid((5.0, 1.25)), B.LocationGrid(2.5)
    names = [B.table_path("d", (x, y)) for x, y in zip(gb.x, gb.y)]
    assert len(set(names)) == 85
    assert B.table_path("d", (0.0, 1.25)).endswith("sky_h0_x+00.0_y+01.2.npz")
    assert B.table_path("d", (0.0, 3.75)).endswith("sky_h0_x+00.0_y+03.8.npz")
    assert B.table_path("d", (-7.5, 2.5)).endswith("sky_h0_x-07.5_y+02.5.npz")
    n25 = {B.table_path("d", (x, y)) for x, y in zip(g25.x, g25.y)}
    shared = [B.table_path("d", (x, y)) for x, y in zip(gb.x, gb.y)
              if abs(y / 2.5 - round(y / 2.5)) < 1e-12]
    assert len(shared) == 45 and set(shared) <= n25
    d = B.SkyTable.states((0.0, 1.25), seed=1)
    t = B.SkyTable(d)
    gb.check_table(t, gb.node_index(0.0, 1.25))
    with pytest.raises(ValueError):
        gb.check_table(t, gb.node_index(0.0, 2.5))
    assert B.parse_spacing("5") == 5.0 and B.parse_spacing("5,1.25") == (5.0, 1.25)


# ------------------------------------------- stage A, G2.10: column identity
def _lat_lon_final_bearing(lat1, lon1, brg, ang):
    """Destination and final bearing on the sphere from latitude/longitude formulas
    (independent of the vector code of ``boundary.geodesic``), degrees."""
    p1, l1, t, d = (np.radians(v) for v in (lat1, lon1, brg, ang))
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(t))
    l2 = l1 + np.arctan2(np.sin(t) * np.sin(d) * np.cos(p1),
                         np.cos(d) - np.sin(p1) * np.sin(p2))
    dl = l1 - l2
    back = np.arctan2(np.sin(dl) * np.cos(p1),
                      np.cos(p2) * np.sin(p1) - np.sin(p2) * np.cos(p1) * np.cos(dl))
    return np.degrees(p2), np.degrees(l2), (np.degrees(back) + 180.0) % 360.0


def _geocentric_latlon(xy):
    r = B.pos_from_xy(xy[0], xy[1])[0]
    return np.degrees(np.arcsin(r[2])), np.degrees(np.arctan2(r[1], r[0]))


def test_column_geometry_is_the_line():
    """The line through the point at h in each line node's direction is, at state
    level, the line the ground table holds at the returned location and azimuth:
    ground nodes, and tangent nodes in the modes "in" and "out" (lines through the
    point with their tangent point ahead / behind)."""
    R = B.R_EARTH_CM
    nodes = B.line_nodes()
    kind, cz, ht = nodes["kind"], nodes["cosz"], nodes["ht_km"]
    az = np.array([15.0, 100.0, 250.0, 333.0])
    for xy in ((0.0, 0.0), (5.0, -2.5), (-4.0, 3.0)):
        rh = B.pos_from_xy(*xy)[0]
        up, north, east = (v[0] for v in B.local_frame(rh[None]))
        for h in (15.0, 30.0):
            for mode in ("table", "in", "out"):
                gx, gy, gaz, absent = B.column_geometry(xy, h, nodes,
                                                        np.tile(az, (kind.size, 1)),
                                                        tangent=mode)
                for i in range(kind.size):
                    if kind[i] == 1 and mode == "table":
                        assert np.allclose(gx[i], xy[0]) and np.allclose(gaz[i], az)
                        continue
                    if kind[i] == 1 and ht[i] >= h:
                        assert absent[i].all()
                        continue
                    assert not absent[i].any()
                    if kind[i] == 0:
                        s = np.sqrt(1 - cz[i] ** 2) * R / (R + h * 1e5)
                        c = np.sqrt(max(1 - s * s, 0.0))
                    else:
                        s = (R + ht[i] * 1e5) / (R + h * 1e5)
                        c = np.sqrt(max(1 - s * s, 0.0)) * (1 if mode == "in" else -1)
                    u = B.arrival_velocity(up, north, east, np.full(az.size, c), az)
                    x0 = np.broadcast_to((R + h * 1e5) * rh, (az.size, 3))
                    r_true, nev = B.entry_state(x0, u)
                    one = {k: v[i:i + 1] for k, v in nodes.items()}
                    for q in range(az.size):
                        g = B.pos_from_xy(gx[i, q], gy[i, q])[0]
                        r_tab, u_tab, _n = B.chain_entry_states(
                            g, one, np.array([[gaz[i, q]]]))
                        assert np.max(np.abs(r_tab[0, 0] - r_true[q])) < 1e-3   # cm
                        assert np.max(np.abs(u_tab[0, 0] - u[q])) < 1e-12


def test_column_m1_phase_north():
    """A synthetic sky of order 1 pointing north (the same in every location's own
    frame) read by the column at a displaced point: cos(phi') with phi' the arrival
    azimuth at the ground location, equal to the analytic phase from the
    latitude/longitude formulas; at the site the phase is that of
    ``shift_cells.frame_rotation_deg`` (bearing az + 180, the ground point lies
    against the arrival direction)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "gates"))
    import shift_cells as SC

    nodes = {"kind": np.zeros(3, int), "cosz": np.array([0.0, 0.1, 0.5]),
             "ht_km": np.zeros(3)}
    phi = np.linspace(0.0, 360.0, 73)[:-1]
    for xy in ((3.0, 4.0), (0.0, 0.0), (-6.0, -2.0)):
        lat, lon = _geocentric_latlon(xy)
        gx, gy, gaz, _a = B.column_geometry(xy, 15.0, nodes, np.tile(phi, (3, 1)))
        al = B.column_angle_deg(nodes, 15.0)
        for i in range(3):
            lat2, lon2, fb = _lat_lon_final_bearing(lat, lon, phi + 180.0, al[i])
            arr = (fb + 180.0) % 360.0
            dphi = np.angle(np.exp(1j * np.radians(gaz[i] - arr)))
            assert np.max(np.abs(dphi)) < 1e-9
            pos = B.pos_from_xy(gx[i], gy[i])
            lat_g = np.degrees(np.arcsin(pos[:, 2]))
            assert np.max(np.abs(lat_g - lat2)) < 1e-9
            # order 1 pointing north: the column's field is cos(phi + delta(phi))
            delta = np.angle(np.exp(1j * np.radians(arr - phi)))
            assert np.max(np.abs(np.cos(np.radians(gaz[i]))
                                 - np.cos(np.radians(phi) + delta))) < 1e-9
            if xy == (0.0, 0.0):
                ref = SC.frame_rotation_deg(al[i], phi + 180.0)
                assert np.max(np.abs(np.degrees(delta) - ref)) < 1e-9
    # sign: at the site, going west (arrival from the east) the frame turns by
    # alpha tan(lat) sin(phi + 180) < 0 to first order
    ref = SC.frame_rotation_deg(B.column_angle_deg(nodes, 15.0)[0], 90.0 + 180.0)
    assert ref < 0


def _uniform_draw_tables(grid, seed=7, verdict=None):
    """Tables on ``grid`` with the same draws (one seed), verdict a function of the
    injection state (default: the dipole Stoermer cutoff), no tracing."""
    import cutoff

    tabs = {}
    for p in range(grid.n):
        d = B.SkyTable.states((grid.x[p], grid.y[p]), seed=seed)
        r = d["r_inj"].reshape(-1, 3)
        u = d["u"].reshape(-1, 3)
        ok = ~d["never_state"].ravel()
        rc = np.full(r.shape[0], np.inf)
        rc[ok] = cutoff.stoermer_gv(r[ok], u[ok])
        d["allowed"] = (d["R"].ravel() > rc).reshape(d["R"].shape) & ~d["never_state"]
        tabs[p] = B.SkyTable(d)
    return tabs


@pytest.fixture(scope="module")
def uniform_tables():
    g = B.LocationGrid(2.5, 10.0)
    return g, _uniform_draw_tables(g)


def test_column_h0_is_the_table_bit_for_bit(ks, uniform_tables):
    """h = 0 on a node returns deficit_lines of the node's table bit for bit (both
    modes; the draws path too, by its own arithmetic)."""
    g, tabs = uniform_tables
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    for xy in ((0.0, 0.0), (5.0, -2.5), (-7.5, 10.0)):
        p = g.node_index(*xy)
        ref = B.deficit_lines(tabs[p], gw, b0)
        for mode in ("draws", "sector"):
            D = B.column_deficit(xy, 0.0, tabs, g, gw, b0, mode=mode)
            assert np.array_equal(D, ref)
    # the draws arithmetic without the short cut: h = 0 off the short cut path
    D, info = B.column_deficit((5.0, -2.5), 1e-12, tabs, g, gw, b0, mode="draws",
                               return_info=True)
    ref = B.deficit_lines(tabs[g.node_index(5.0, -2.5)], gw, b0)
    assert not info.get("short_cut") and np.max(np.abs(D - ref)) <= 1e-12 * ref.max()


def test_column_h0_off_node_is_bilinear(ks, uniform_tables):
    """h = 0 between nodes: the bilinear combination of the four tables (G2.4(a))."""
    g, tabs = uniform_tables
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    xy = (1.0, -3.5)
    idx, w, _in = g.weights_xy(xy[0], xy[1])
    ref = sum(w[0, c] * B.deficit_lines(tabs[int(idx[0, c])], gw, b0)
              for c in range(4))
    for mode in ("draws", "sector"):
        D = B.column_deficit(xy, 0.0, tabs, g, gw, b0, mode=mode)
        assert np.max(np.abs(D - ref)) <= 1e-12 * ref.max()


def test_column_refuses_other_draws_and_outside(ks, mock_tables):
    """Draws mode needs one set of draws; a line leaving the grid is refused."""
    g, tabs = mock_tables                     # seeds 100 + i: other draws
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    with pytest.raises(ValueError):
        B.column_deficit((1.0, 1.0), 15.0, tabs, g, gw, b0, mode="draws")
    with pytest.raises(ValueError):
        B.column_deficit((8.0, 8.0), 15.0, tabs, g, gw, b0, mode="sector")


# ------------------------------------------ stage A, G2.9: energy levels
def _b0(ks):
    names = list(ks.species)
    return ks.phi_top[[names.index("p+"), names.index("n0")]]


def test_energy_level0_is_group_weights(ks):
    """Level 0 gives the deficit of ``deficit_lines`` (GroupWeights) and b0."""
    b0 = _b0(ks)
    gw = B.GroupWeights(ks.e_bins, "GSFG:GH")
    EL = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 0)
    d = B.SkyTable.states((0.0, 0.0), seed=4)
    rng = np.random.default_rng(1)
    d["allowed"] = rng.random(d["az"].shape) > 0.5
    t = B.SkyTable(d)
    ref = B.deficit_lines(t, gw, b0)
    D = EL.deficit_lines(t)
    assert np.max(np.abs(D - ref)) <= 1e-14 * b0.max()
    assert np.array_equal(EL.b0, b0)


@pytest.mark.parametrize("level", [1, 3])
def test_energy_levels_conserve_the_content(ks, level):
    """Every level redistributes the true nucleon content (flux dE) and nothing
    else: sum_k b0_n,k dE_k / phi_k = sum_k flux_k dE_k."""
    b0 = _b0(ks)
    EL = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, level)
    dE = np.diff(ks.e_bins)
    tot = (EL.gw.flux * dE).sum(1)
    got = (EL.b0 / EL.phi * dE).sum(1)
    # (the quadrature panels of the sub-bins differ from those of GroupWeights)
    assert np.max(np.abs(got / tot - 1)) < 1e-9
    # the deficit of a fully forbidden sky is the level's whole boundary below the
    # ladder; of a fully allowed sky zero
    nr = EL.W.shape[-1]
    assert np.allclose(EL.deficit(np.zeros(nr)), (EL.b0 - EL.above).T, rtol=1e-12,
                       atol=0)
    assert np.all(EL.deficit(np.ones(nr)) == 0)


def test_energy_levels_converge_at_second_order(ks):
    """Sharp cutoffs (rungs below R_c forbidden), averaged over 40 cutoffs from 5 to
    40 GV (one step alone aliases with the sub-bin edges): the mean move of
    successive levels falls by about 4 (second order in the sub-bin width)."""
    b0 = _b0(ks)
    edges = B.ladder_edges()
    rc = np.geomspace(5.0, 40.0, 40)
    allowed = (edges[None, :-1] >= rc[:, None]).astype(float)       # (40, nr)
    D = [B.EnergyLevels(ks.e_bins, ks.e_grid, b0, n).deficit(allowed)
         for n in range(1, 5)]
    mv = [np.abs(D[n + 1] - D[n]).sum(axis=(1, 2)).mean() for n in range(3)]
    r = [mv[n] / mv[n + 1] for n in range(2)]
    assert all(3.0 < v < 5.5 for v in r), (mv, r)


# ------------------------------- stage A, phase 1b, T4: moments and bin shares
def test_energy_levels_bin_shares(ks):
    """bin_shares: every sub-bin keeps the shares of its bin; level 0 unchanged;
    b0 the same as without the option (it depends on the contents only)."""
    b0 = _b0(ks)
    a = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 1)
    b = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 1, bin_shares=True)
    assert np.max(np.abs(a.b0 - b.b0)) <= 1e-12 * b0.max()
    assert not np.allclose(a.W, b.W)
    z = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 0, bin_shares=True)
    assert np.array_equal(z.W, b0[:, :, None] * z.gw.C)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_energy_moments_keep_b0_and_full_cuts(ks, order):
    """b0 unchanged (rounding); a fully allowed sky gives zero; a fully forbidden
    sky gives the level-0 deficit in the bins whose neighbourhood lies wholly below
    the last ladder edge (a bin that straddles 60 GV is partly cut); order 0 is
    GroupWeights bit for bit."""
    b0 = _b0(ks)
    EM = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, order)
    assert np.max(np.abs(EM.b0 - b0)) <= 1e-12 * b0.max()
    nr = EM.W.shape[-1]
    ref = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 0)
    assert np.max(np.abs(EM.deficit(np.ones(nr)))) <= 1e-12 * b0.max()
    ab = EM.gw.above.max(0) > 0
    below = ~(ab | np.roll(ab, 1) | np.roll(ab, -1))
    d = EM.deficit(np.zeros(nr)) - ref.deficit(np.zeros(nr))
    assert np.max(np.abs(d[below])) <= 1e-12 * b0.max()
    if order == 0:
        assert np.array_equal(EM.W, b0[:, :, None] * EM.gw.C)


def test_energy_moments_sign_of_a_cutoff(ks):
    """A cutoff inside a bin: the cut part is the low-energy part, its first moment
    about the centroid is negative, so order 1 moves deficit from k + 1 to k - 1
    (towards the lower yield): the summed deficit is conserved."""
    b0 = _b0(ks)
    edges = B.ladder_edges()
    al = (edges[:-1] >= 12.0).astype(float)
    d0 = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 0).deficit(al)
    d1 = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 1).deficit(al)
    dE = np.diff(ks.e_bins)
    phi = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 1).phi
    n0 = (d0 * dE[:, None] / phi.T).sum(0)
    n1 = (d1 * dE[:, None] / phi.T).sum(0)
    assert np.allclose(n0, n1, rtol=1e-12)
    assert np.any(d1 - d0 != 0)
