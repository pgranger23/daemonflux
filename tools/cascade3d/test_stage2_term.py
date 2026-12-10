"""G2.16 items 2 to 6 and 8 at small size (toy kernel set of ``test_toy3d`` on a
coarse grid), and the pieces of ``stage2_term`` (orders, vertical tops, weights).
Item 1 (bit for bit against the stored tangents) and item 7 (the known answer,
``test_g216_item7.py``) are run by ``gates/g2_16.py``.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/test_stage2_term.py -q
-p no:cacheprovider --basetemp=...``
"""

import numpy as np
import pytest

R_SMALL = 6391.0e5


def small_setup(absorb_only=False):
    import grid
    import kernelset as K
    import rays
    import solver3d as S3

    atm = grid.ExponentialAtmosphere(1.225e-3, 7.0e5, 80.0e5, R_SMALL)
    lev = grid.make_levels(atm, spec=((np.inf, 2.0),))
    fam = grid.make_line_family(lev, n_ground=12, r_e=R_SMALL)
    ry = rays.Rays(atm, lev, fam, n_sub=2)
    ks = K.toy_cascade(lam_p=90.0, dec_c=1.0 / 4.0e5, phi_top=1.0, g=0.25,
                       kappa=2.0, L=16)
    if absorb_only:
        d = dict(ks.d)
        d["Y"] = np.zeros_like(d["Y"])
        d["inv_dec"] = np.zeros_like(d["inv_dec"])
        ks = K.KernelSet(d)
    ts = S3.TangentSolver(ry, ks, store_nodes=True)
    return ry, ks, ts


@pytest.fixture(scope="module")
def setup():
    return small_setup()


def _top(ks, ry, val=1.0):
    t = np.zeros(ks.phi_top.shape + (ry.Nl,))
    ip, kb = [int(x) for x in np.argwhere(ks.phi_top != 0)[0]]
    t[ip, kb] = val
    return t


def _rand_src(ts, ry, seed):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.5, 1.5, (ts.sv.nT, ts.sv.nE, ry.N))
    return s * np.asarray(ry.node_rho)[None, None, :]


def test_mult_trig_exact():
    a = np.linspace(0, 2 * np.pi, 7)
    f = {(0, "c"): 1.3, (1, "c"): 0.7, (1, "s"): -0.4, (2, "s"): 0.9}
    import stage2_term as T2

    def val(d, x):
        return sum(v * (np.cos(m * x) if p == "c" else np.sin(m * x))
                   for (m, p), v in d.items())
    for trig, fn in (("cos", np.cos), ("sin", np.sin)):
        g = T2.mult_trig(f, trig)
        assert np.max(np.abs(val(g, a) - fn(a) * val(f, a))) < 1e-14


def test_radius_weights():
    import stage2_term as T2

    assert np.allclose(T2.radius_weights(5.0), [1, 0, 0])
    assert np.allclose(T2.radius_weights(20.0), [0.5, 0.5, 0])
    assert np.allclose(T2.radius_weights(46.0), [0, 0.2, 0.8])
    assert np.allclose(T2.radius_weights(60.0), [0, 0, 1])


def test_item2_zero_source(setup):
    ry, ks, ts = setup
    t = _top(ks, ry)
    o1 = ts.solve(np.stack([t, t]), [0, 1])
    z = np.zeros((2, ts.sv.nT, ts.sv.nE, ry.N))
    o2 = ts.solve(np.stack([t, t]), [0, 1], dsrc=z)
    for k in ("d_emis", "d_F_ground", "d_F"):
        a, b = np.asarray(o1[k]), np.asarray(o2[k])
        assert np.max(np.abs(a - b)) <= 1e-14 * np.abs(a).max()
    # a zero top and a zero source: zero response exactly
    o3 = ts.solve(np.stack([0 * t]), [1], dsrc=z[:1])
    assert not np.any(np.asarray(o3["d_emis"])) and not np.any(
        np.asarray(o3["d_F"]))


def test_item3_linear(setup):
    ry, ks, ts = setup
    z = np.zeros(ks.phi_top.shape + (ry.Nl,))
    S1, S2 = _rand_src(ts, ry, 1), _rand_src(ts, ry, 2)
    assert np.all(S1 != 0) and np.all(S2 != 0)
    o = ts.solve(np.stack([z, z, z, z]), [1, 1, 1, 1],
                 dsrc=np.stack([S1, 2 * S1, S2, S1 + S2]))
    for key in ("d_emis", "d_F_ground", "d_F"):
        a = np.asarray(o[key])
        big = np.abs(a).max()
        assert np.max(np.abs(a[1] - 2 * a[0])) <= 1e-12 * big
        assert np.max(np.abs(a[3] - a[0] - a[2])) <= 1e-12 * big


def test_item4_layers_add_up(setup):
    import layers as LY
    import stage2_term as T2

    ry, ks, ts = setup
    z = np.zeros(ks.phi_top.shape + (ry.Nl,))
    S1 = _rand_src(ts, ry, 3)
    r = T2.run_tangents(ts, [(1, "s", z)], 5, LY.masks(ry, LY.COARSE_KM),
                        dsrc={(1, "s"): S1}, log=lambda s: None)
    whole = r["dI"]
    lay = r["dI_layers"].sum(axis=0)
    assert np.max(np.abs(lay - whole)) <= 1e-12 * np.abs(whole).max()


def test_item5_closed_case():
    """Absorption only; a source c rho per node on the parent: the field at the
    ground of every ground chain is c (1 - exp(-lambda X_g)) / lambda, X_g the
    grammage of the chain from the top to the ground (sum of its segments)."""
    ry, ks, ts = small_setup(absorb_only=True)
    nT, nE = ts.sv.nT, ts.sv.nE
    ip, kb = [int(x) for x in np.argwhere(ks.phi_top != 0)[0]]
    qT = list(ts.sv.T).index(ip)
    c = 0.37
    src = np.zeros((nT, nE, ry.N))
    src[qT, kb] = c * np.asarray(ry.node_rho)
    z = np.zeros(ks.phi_top.shape + (ry.Nl,))
    o = ts.solve(np.stack([z]), [0], dsrc=src[None])
    Fg = np.asarray(o["d_F_ground"])[0, kb, qT]          # (n_ground,)
    lam = float(ks.params()["inv_lambda"][ip, kb])
    want = []
    for j in ry.ground_line:
        Xg = 0.0
        for q in range(ry._breaks[j]):
            Xg += ry.seg_X[ry.chain_seg[j, q]]
        want.append(c * (1 - np.exp(-lam * Xg)) / lam)
    want = np.array(want)
    assert np.max(np.abs(Fg - want)) <= 1e-10 * np.abs(want).max(), (Fg, want)


def test_item6_source_of_H(setup):
    """f_g on the parent equal to its uncollided part and a named pattern on C: the
    source is zero on the parent and -Omega . f on C, exactly."""
    import stage2_term as T2

    ry, ks, ts = setup
    t = _top(ks, ry)
    T_idx = list(ts.sv.T)
    unc = T2.uncollided_field(ry, ks.params(), t, T_idx)
    ip = int(np.argwhere(ks.phi_top != 0)[0][0])
    qP = T_idx.index(ip)
    qC = [q for q in range(len(T_idx)) if q != qP][0]
    rng = np.random.default_rng(5)
    f = unc.copy()
    pat = rng.uniform(-1, 1, (ts.sv.nE, ry.N))
    f[:, qC] = pat
    coll = {(0, "c"): f - unc}
    src = T2.source_H(coll, {}, ry, "E")
    c = np.asarray(ry.node_mu)
    s = np.sqrt(np.clip(1 - c * c, 0, None))
    assert set(src) == {(1, "s")}
    v = src[(1, "s")]                                     # (nT, nE, N)
    assert not np.any(v[qP])
    assert np.array_equal(v[qC], s[None] * pat)


def test_item6_uncollided_is_the_parent_field(setup):
    """In the toy the parent has no production of its own: the solver's parent
    tangent field is its uncollided part (the subtraction leaves rounding)."""
    import stage2_term as T2

    ry, ks, ts = setup
    t = _top(ks, ry)
    o = ts.solve(np.stack([t]), [0])
    T_idx = list(ts.sv.T)
    ip = int(np.argwhere(ks.phi_top != 0)[0][0])
    qP = T_idx.index(ip)
    unc = T2.uncollided_field(ry, ks.params(), t, T_idx)
    F = np.asarray(o["d_F"])[0]
    assert np.max(np.abs(F[:, qP] - unc[:, qP])) <= 1e-12 * np.abs(unc).max()


def test_item8_reproduces_itself(setup):
    ry, ks, ts = setup
    t = _top(ks, ry)
    a = ts.solve(np.stack([t]), [0])
    b = ts.solve(np.stack([t]), [0])
    for k in ("d_emis", "d_F", "d_F_ground"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k]))
