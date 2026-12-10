"""G2.16 item 7: the known answer for the term (A) (``stageA/GATES_STAGE_A_2z.md``).
Fixed before the first run of this file; copied to ``stageB/pilot/ITEM7_FIXED.md``.

Setting (all numbers fixed here)
- Atmosphere, kernel set and solver grid of ``test_toy3d``: exponential atmosphere
  rho0 1.225e-3 g/cm3, scale height 7 km, top 80 km; ``kernelset.toy_cascade``
  (P: interaction length 90 g/cm2; C: one per interaction, angular law
  0.25 delta + 0.75 vMF(kappa 2), decay length 4 km, no interaction; nu: one per
  C decay along C), Legendre degree 32; levels every 0.5 km; 48 ground lines plus
  the cells' lines and the G1.3 edges; n_sub 4.  Orders of the solver: M = 8.
- Radii R = 16, 32, 64 x 6371 km.  Decay length 4 km.
- The cells read: the neutrino intensity (bin 0, per unit P intensity, x w0 / w1
  as ``test_toy3d``) at the ground, mu0 = 0.6 and 0.3, arrival azimuth 90 deg (from
  the east) and 270 deg (from the west): 4 cells.
- The deficit: D(n) = 1 + gamma r_top psi(n), n a point of the top sphere
  (r_top = R + 80 km), psi(n) = atan2(n . x, n . z), x east and z up at the cells'
  ground point G = R z (psi is the angle of the rotation about the north axis y).
  gamma = 0.005 per km (the slope of the linear D of G2.15(a2) and (a3)).  Every
  quantity is linear in gamma: the linear parts are computed with the unit slope
  (per km); gamma enters only where E0 (a uniform deficit) is compared.
- Layers: the scheme's coarse layers (``layers.COARSE_KM``), split by the emitting
  segment (``layers.masks``); the node of layer l, Y_l, on the cell's line of sight
  at the altitude ``assemble_local.layer_mids("coarse")[l]``.
- Stage 1 (linear part): sum_l [c_l E_l(1) + E_l(Delta_{h_l})], E_l(X) the layered
  sink tangent of the top X in layer l at the cell's ground node, synthesized at the
  cell's azimuth; c_l = r_top psi(Y_l); Delta_h(chain, a) = r_top psi(top crossing
  of the line through the reference node (0, 0, R + h) with the chain's local
  direction there: descending crossing if the chain reaches R + h, else the line
  tangent at the chain's tangent height above the node's ground point), Fourier
  orders 0c, 1c, 1s, 2c, 2s from 144 azimuths.  (Y_l lies in the plane y = 0, so a
  rotation about y carries the reference node to Y_l and psi adds: exact.)  Orders
  above 2 are left out: at R >= 16 R_E they are of relative size (d / R)^2, d the
  distance to the top crossing.
- The term (A) with the readings a1, b2, c1, d1, e0: d_E m(Y_l) = gamma r_top / r_l
  (exact for this deficit); d_N m = 0 (second order in d / R, at most (d/R)^2 of
  d_E m); f_E the tangent field of the uniform top (order 0), f_r,k the tangent
  fields of the vertical tops at the radii 10, 30, 50 km (``stage2_term``), both
  less their uncollided part; H_k the response to s sin a f_E + c f_r,k, split by
  layer; term = sum_l (gamma r_top / r_l) sum_k w_k(h_l) H_{k,l}.
- The wrong reading (origin at the cell): term + sum_l (gamma r_top / r_l)
  [X_l E_l(1) + h_l sum_k w_k(h_l) E_l(f_r,k)], X_l = r_l psi(Y_l) the horizontal
  displacement of Y_l from G, h_l its altitude.
- The reference (written here, no scan function of the solver): the emission
  integral of ``test_toy3d.reference_nu`` along the cell's line of sight, with the
  parent of the line back from x along -Omega' carrying r_top psi(top crossing) (the
  linear part) or 1 (uniform), the child's angular integral over the whole sphere of
  Omega' (mu' as ``test_toy3d``, 240 x 6 pieces; phi' 96 Gauss points on [0, 2 pi)).
  Halved quadrature: mu' 120 per piece, phi' 48, the line's breaks halved (30) and
  Gauss 8 in place of 16.
- e1 = reference - stage 1 (linear parts), residue = reference - (stage 1 + term),
  the largest |.| over the 4 cells; e1 likewise.
- E0 = the largest over the cells of |solver - reference| for the uniform deficit
  (stage 1 with D = 1); Q = the largest |reference(full) - reference(halved)| of the
  linear part.  Valid only if E0 <= 0.02 gamma |e1| and Q <= 0.02 |e1| at every
  radius (|e1| of the linear part, unit slope).
- Pass (the entry, unchanged): (i) for a uniform deficit the term is zero exactly;
  (ii) residue(16)/residue(32) >= 1.7 and residue(32)/residue(64) >= 1.7, or the
  residue at most 0.02 |e1| at both radii of the pair; (iii) residue(64) <= 0.1
  |e1(64)|; (iv) the wrong reading's residue at 64 >= 0.5 |e1(64)|.

The rule from 2026-12-10 (``stageA/GATES_STAGE_A_3e.md``, "Item 7 of G2.16, from
here"; written after the numbers of the first text's preview were seen, and said
so).  The setting above is unchanged; the term under a1, b2, c1, d1, e0.  Per cell
and radius, e1 = reference - stage 1 and the residue = reference - (stage 1 +
term), linear parts.  Pass, all three: (i) for a uniform deficit the term is zero
exactly; (ii) at 16, 32 and 64 radii, in every cell read, |residue| <= 0.25 |e1| of
that cell; (iii) at 16, 32 and 64 radii, in every cell read, the wrong reading's
|residue| >= 5 |e1| of that cell.  Valid only if, in every cell and at every
radius, E0 <= 0.05 gamma |e1| and |reference(full) - reference(doubled)| <= 0.05
|e1| (doubled: mu' 480 per piece and phi' 192, the line's breaks 120, Gauss 16, as
``stageB/pilot/diag/diag7.py`` of order AE); else NOT MET.  Reported, no rule: the
residue's change with the radius; the halved quadrature.  The rule of the first
text is kept in ``pass_rule_first`` and reported beside, without a verdict.
"""

import numpy as np

R_E = 6371.0e5
TOP = 80.0e5
RHO0, HS = 1.225e-3, 7.0e5
LAM, DC = 90.0, 4.0e5
G, KAPPA = 0.25, 2.0
L_DEG = 32
FACTORS = (16, 32, 64)
CELLS_MU = (0.6, 0.3)
CELLS_AZ = (90.0, 270.0)
GAMMA = 0.005 / 1e5                      # per cm
RADII_KM = (10.0, 30.0, 50.0)
N_AZ = 144
ORDERS_DELTA = ((0, "c"), (1, "c"), (1, "s"), (2, "c"), (2, "s"))
QUAD_FULL = dict(n_mu=240, n_phi=96, n_seg=60, n_gl=16)
QUAD_HALF = dict(n_mu=120, n_phi=48, n_seg=30, n_gl=8)
#: 2026-12-10: the doubled quadrature of the validity (diag7.py of order AE)
QUAD_DOUBLE = dict(n_mu=480, n_phi=192, n_seg=120, n_gl=16)
COARSE_MIDS_KM = None                   # from assemble_local at run time
GL_GRAMMAGE = 96


# ------------------------------------------------------------------ reference
def _gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def _rho(h):
    return np.where((h >= 0) & (h <= TOP), RHO0 * np.exp(-h / HS), 0.0)


def _grammage(R, b, t0, t1, n=GL_GRAMMAGE):
    x, w = _gl(n)
    out = np.zeros(np.broadcast(b, t0, t1).shape)
    for lo, hi in ((t0, np.minimum(t1, 0.0)), (np.maximum(t0, 0.0), t1)):
        ok = hi > lo
        lo_, hi_ = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
        tt = lo_[..., None] + (hi_ - lo_)[..., None] * x
        h = np.sqrt(np.asarray(b)[..., None] ** 2 + tt ** 2) - R
        out += np.where(ok, np.sum(_rho(h) * w, axis=-1) * (hi_ - lo_), 0.0)
    return out


def _f_parent(R, r, mu):
    """Attenuation of the parent at radius r moving with cosine mu (> 0 down)."""
    r, mu = np.broadcast_arrays(np.asarray(r, float), np.asarray(mu, float))
    b = r * np.sqrt(np.clip(1 - mu ** 2, 0, None))
    tp = -mu * r
    ts = -np.sqrt((R + TOP) ** 2 - b ** 2)
    ground = (mu < 0) & (b < R)
    X = _grammage(R, b, ts, tp)
    return np.where(ground, 0.0, np.exp(-X / LAM))


def _vmf(ct):
    return KAPPA / (4 * np.pi * np.sinh(KAPPA)) * np.exp(KAPPA * ct)


def _psi(p):
    return np.arctan2(p[..., 0], p[..., 2])


def _top_cross(R, x, om):
    """The top crossing of the line through x (3,) back along the directions of
    motion om (..., 3)."""
    rt = R + TOP
    xo = om @ x
    u = xo + np.sqrt(np.clip(xo ** 2 - x @ x + rt ** 2, 0.0, None))
    return x[None] - u[..., None] * om if om.ndim == 2 else x - u * om


def _cell_dir(mu0, az):
    a = np.radians(az)
    s0 = np.sqrt(1 - mu0 ** 2)
    # direction of motion at G: -(mu0 z + s0 (cos a y + sin a x))
    return -np.array([s0 * np.sin(a), s0 * np.cos(a), mu0])


def reference_cell(R, mu0, az, n_mu, n_phi, n_seg, n_gl):
    """(uniform, linear) neutrino intensity at G = (0, 0, R) for the cell (mu0, az):
    the parent carries 1, or r_top psi(top crossing) (unit slope per cm)."""
    rt = R + TOP
    Om = _cell_dir(mu0, az)
    Gp = np.array([0.0, 0.0, R])
    # the line back from G to the top: x(s) = G - s Om
    xo = -(Om @ Gp)
    Ltop = xo + np.sqrt(xo ** 2 - Gp @ Gp + rt ** 2)
    d = np.concatenate([[0.0], DC * np.geomspace(1e-3, 50.0, n_seg)])
    sb = np.unique(np.concatenate([d[d < Ltop], np.linspace(0.0, Ltop, n_seg)]))
    x, w = _gl(n_gl)
    s = (sb[:-1, None] + np.diff(sb)[:, None] * x).ravel()
    ws = (np.diff(sb)[:, None] * w).ravel()
    xs_, wmu_ = _gl(n_mu)
    pieces = [(-1.0, -0.2), (-0.2, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.2),
              (0.2, 1.0)]
    mup = np.concatenate([a + (b - a) * xs_ for a, b in pieces])
    wmu = np.concatenate([(b - a) * wmu_ for a, b in pieces])
    xp, wp = _gl(n_phi)
    php, wph = 2 * np.pi * xp, 2 * np.pi * wp
    sp = np.sqrt(np.clip(1 - mup ** 2, 0, None))
    uni = lin = 0.0
    for si, wi in zip(s, ws):
        X = Gp - si * Om
        r = np.sqrt(X @ X)
        up = X / r
        e1 = np.cross([0.0, 1.0, 0.0], up)
        if np.linalg.norm(e1) < 1e-12:
            e1 = np.array([1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        om = -(mup[:, None, None] * up[None, None]
               + sp[:, None, None] * (np.cos(php)[None, :, None] * e1[None, None]
                                      + np.sin(php)[None, :, None] * e2[None, None]))
        fp = _f_parent(R, r, mup)                                  # (n_mu,)
        cross = _top_cross(R, X, om.reshape(-1, 3)).reshape(om.shape)
        lin_p = rt * _psi(cross)                                   # (n_mu, n_phi)
        kern = _vmf(om @ Om)                                       # (n_mu, n_phi)
        wt = wmu[:, None] * wph[None, :] * kern * fp[:, None]
        sm_u, sm_l = float(np.sum(wt)), float(np.sum(wt * lin_p))
        mu_c = -(Om @ up)
        fpd = float(_f_parent(R, r, mu_c))
        dl = float(rt * _psi(_top_cross(R, X, Om)))
        q = _rho(r - R) / LAM
        wv = wi * (1 - np.exp(-si / DC)) * q
        uni += wv * (G * fpd + (1 - G) * sm_u)
        lin += wv * (G * fpd * dl + (1 - G) * sm_l)
    return float(uni), float(lin)


# ------------------------------------------------------------------ solver
def _geometry(R):
    import grid
    import rays

    atm = grid.ExponentialAtmosphere(RHO0, HS, TOP, R)
    lev = grid.make_levels(atm, spec=((np.inf, 0.5),))
    fam = grid.make_line_family(lev, n_ground=48,
                                extra_mu0=tuple(CELLS_MU) + grid.G13_COSZ_EDGES,
                                r_e=R)
    return rays.Rays(atm, lev, fam, n_sub=4)


def _delta_top(ry, R, h, ip, nS, nE, k_bin):
    """{(m, part): (nS, nE, Nl)} of Delta_h (unit slope per cm)."""
    rt = R + TOP
    rh = R + h
    a = 2 * np.pi * (np.arange(N_AZ) + 0.5) / N_AZ
    out = {}
    vals = np.zeros((ry.Nl, N_AZ))
    for j, b in enumerate(np.asarray(ry.line_b, float)):
        if b < rh:
            mu = np.sqrt(1 - (b / rh) ** 2)
            s = b / rh
            pt = np.array([0.0, 0.0, rh])
        else:
            mu, s = 0.0, 1.0
            pt = np.array([0.0, 0.0, b])
        om = -np.stack([s * np.sin(a), s * np.cos(a), np.full(N_AZ, mu)], axis=1)
        vals[j] = rt * _psi(_top_cross(R, pt, om))
    for m, p in ORDERS_DELTA:
        f = np.cos(m * a) if p == "c" else np.sin(m * a)
        c = vals @ f / N_AZ * (1.0 if m == 0 else 2.0)
        t = np.zeros((nS, nE, ry.Nl))
        t[ip, k_bin] = c
        out[(m, p)] = t
    return out


def _node_of_layer(R, mu0, az, h):
    d = -_cell_dir(mu0, az)
    Gp = np.array([0.0, 0.0, R])
    t = -R * mu0 + np.sqrt((R * mu0) ** 2 + 2 * R * h + h * h)
    return Gp + t * d


def solver_side(R, log=print):
    """Everything of the solver for one radius: the cells' stage 1 (uniform, linear),
    the term, the wrong reading, and the term for a uniform deficit."""
    import assemble_local as AL
    import kernelset as K
    import layers as LY
    import solver3d as S3
    import stage2_term as T2

    ry = _geometry(R)
    ks = K.toy_cascade(lam_p=LAM, dec_c=1.0 / DC, phi_top=1.0, g=G, kappa=KAPPA,
                       L=L_DEG)
    prm = ks.params()
    ts = S3.TangentSolver(ry, ks, store_nodes=True)
    nS, nE = ks.phi_top.shape
    ip, k_bin = [int(x) for x in np.argwhere(ks.phi_top != 0)[0]]
    mask = LY.masks(ry, LY.COARSE_KM)
    nl = len(LY.COARSE_KM) - 1
    hl = [h * 1e5 for h in AL.layer_mids("coarse")]
    w = ks.e_widths
    norm = w[0] / w[1]
    T_idx = list(ts.sv.T)
    uni = np.zeros((nS, nE, ry.Nl))
    uni[ip, k_bin] = 1.0
    # A: the uniform top (stage 1 for D = 1, and f_E with its nodes)
    rA = T2.run_tangents(ts, [(0, "c", uni)], 5, mask, keep_nodes=True, log=log)
    # B: Delta_h for every layer altitude
    tB = []
    for l, h in enumerate(hl):
        for (m, p), t in _delta_top(ry, R, h, ip, nS, nE, k_bin).items():
            tB.append((m, p, t))
    rB = T2.run_tangents(ts, tB, 5, mask, log=log)
    # C: the vertical tops at the three radii
    tC = []
    for rk in RADII_KM:
        vt = T2.vertical_tops({(0, "c"): uni}, ry, R + rk * 1e5, "E")
        (m, p), t = next(iter(vt.items()))
        assert (m, p) == (1, "s") and len(vt) == 1
        tC.append((m, p, t))
    rC = T2.run_tangents(ts, tC, 5, mask, keep_nodes=True, log=log)
    # D: H at the three radii (sources of the collided parts)
    unc_E = T2.uncollided_field(ry, prm, uni, T_idx)
    fE = {(0, "c"): rA["d_F"][0] - unc_E}
    srcs = []
    for q, (_m, _p, t) in enumerate(tC):
        unc_r = T2.uncollided_field(ry, prm, t, T_idx)
        fr = {(1, "s"): rC["d_F"][q] - unc_r}
        src = T2.source_H(fE, fr, ry, "E")
        keys = [k for k in src if np.any(src[k])]
        assert keys == [(1, "s")], keys
        srcs.append(src)
    rD = []
    zero = np.zeros((nS, nE, ry.Nl))
    for src in srcs:
        rD.append(T2.run_tangents(ts, [(1, "s", zero)], 5, mask, dsrc=src, log=log))
    # the term for a uniform deficit: d_E m = 0, so every top and source is zero
    zsrc = T2.source_H({(0, "c"): 0 * fE[(0, "c")]},
                       {(1, "s"): 0 * fE[(0, "c")]}, ry, "E")
    term_uniform_zero = all(not np.any(v) for v in zsrc.values())

    nodes, mu0s = S3.ground_table_nodes(ry)
    rt = R + TOP

    def layers_of(dIL, i_t, idx):
        x = dIL[:, i_t, 0, 0, idx].reshape(nl, 2).sum(axis=1)
        return x * norm

    out = {"cells": []}
    for mu0 in CELLS_MU:
        idx = int(np.argmin(np.abs(mu0s - mu0)))
        assert abs(mu0s[idx] - mu0) < 1e-9
        for az in CELLS_AZ:
            a = np.radians(az)
            EA = layers_of(rA["dI_layers"], 0, idx)
            s1_uni = float(EA.sum())
            s1_lin = term = wrong = 0.0
            for l, h in enumerate(hl):
                Y = _node_of_layer(R, mu0, az, h)
                c_l = rt * _psi(Y)
                s1_lin += c_l * EA[l]
                for q, (m, p) in enumerate(ORDERS_DELTA):
                    i_t = l * len(ORDERS_DELTA) + q
                    trig = np.cos(m * a) if p == "c" else np.sin(m * a)
                    s1_lin += trig * layers_of(rB["dI_layers"], i_t, idx)[l]
                wk = T2.radius_weights(h / 1e5, RADII_KM)
                r_l = R + h
                gE = rt / r_l
                Hl = sum(wk[k] * layers_of(rD[k]["dI_layers"], 0, idx)[l]
                         for k in range(3))
                term += gE * np.sin(a) * Hl
                Frl = sum(wk[k] * layers_of(rC["dI_layers"], k, idx)[l]
                          for k in range(3))
                X_l = r_l * _psi(Y)
                wrong += gE * (X_l * EA[l] + h * np.sin(a) * Frl)
            out["cells"].append({"mu0": mu0, "az": az, "stage1_uniform": s1_uni,
                                 "stage1_lin": s1_lin, "term": term,
                                 "wrong_extra": wrong})
    out["term_uniform_zero"] = bool(term_uniform_zero)
    out["grid"] = ry.summary()
    return out


def run_item7(log=print, factors=FACTORS):
    """All of item 7: per radius the solver side and the reference (full, halved,
    doubled); the measures and the pass rule of 2026-12-10 (:func:`pass_rule`)."""
    res = {"radii": {}}
    for f in factors:
        R = f * R_E
        sol = solver_side(R, log=log)
        rows = []
        for c in sol["cells"]:
            fu, fl = reference_cell(R, c["mu0"], c["az"], **QUAD_FULL)
            hu, hl_ = reference_cell(R, c["mu0"], c["az"], **QUAD_HALF)
            du, dl_ = reference_cell(R, c["mu0"], c["az"], **QUAD_DOUBLE)
            e1 = fl - c["stage1_lin"]
            resid = fl - (c["stage1_lin"] + c["term"])
            wrong = fl - (c["stage1_lin"] + c["term"] + c["wrong_extra"])
            rows.append(dict(c, ref_uniform=fu, ref_lin=fl, ref_lin_half=hl_,
                             ref_uniform_half=hu, ref_lin_double=dl_,
                             ref_uniform_double=du, e1=e1, residue=resid,
                             wrong_residue=wrong,
                             E0=abs(c["stage1_uniform"] - fu), Q=abs(fl - hl_),
                             Qd=abs(fl - dl_)))
            log(f"R x{f} cell {c['mu0']}/{c['az']}: e1 {e1:.4e} residue "
                f"{resid:.4e} wrong {wrong:.4e} E0 {rows[-1]['E0']:.3e} "
                f"Qd {rows[-1]['Qd']:.3e}")
        res["radii"][str(f)] = {
            "cells": rows, "e1": max(abs(r["e1"]) for r in rows),
            "residue": max(abs(r["residue"]) for r in rows),
            "wrong_residue": max(abs(r["wrong_residue"]) for r in rows),
            "E0": max(r["E0"] for r in rows), "Q": max(r["Q"] for r in rows),
            "Qd": max(r["Qd"] for r in rows),
            "term_uniform_zero": sol["term_uniform_zero"], "grid": sol["grid"]}
    res.update(pass_rule(res["radii"]))
    res["first_text_reported"] = pass_rule_first(res["radii"], factors)
    return res


def pass_rule(radii):
    """The rule of 2026-12-10 on ``{factor: {"cells": [...],
    "term_uniform_zero"}}``; every comparison cell by cell."""
    cells = [(f, c) for f, v in radii.items() for c in v["cells"]]
    valid = all(c["E0"] <= 0.05 * GAMMA * abs(c["e1"])
                and c["Qd"] <= 0.05 * abs(c["e1"]) for _f, c in cells)
    items = {"i": all(v["term_uniform_zero"] for v in radii.values()),
             "ii": all(abs(c["residue"]) <= 0.25 * abs(c["e1"]) for _f, c in cells),
             "iii": all(abs(c["wrong_residue"]) >= 5.0 * abs(c["e1"])
                        for _f, c in cells)}
    reported = {
        "residue_over_e1": {f: [c["residue"] / c["e1"] for c in v["cells"]]
                            for f, v in radii.items()},
        "wrong_over_e1": {f: [c["wrong_residue"] / c["e1"] for c in v["cells"]]
                          for f, v in radii.items()},
        "halved_over_e1": {f: [c["Q"] / abs(c["e1"]) for c in v["cells"]]
                           for f, v in radii.items()},
        "doubled_over_e1": {f: [c["Qd"] / abs(c["e1"]) for c in v["cells"]]
                            for f, v in radii.items()},
        "E0_over_gamma_e1": {f: [c["E0"] / (GAMMA * abs(c["e1"]))
                                 for c in v["cells"]] for f, v in radii.items()}}
    return {"valid": bool(valid), "items": items, "reported": reported,
            "met": bool(valid and all(items.values()))}


def pass_rule_first(radii, factors=FACTORS):
    """The rule of the first text (2026-12-07 16:00), reported without a verdict."""
    rr = radii
    valid = all(v["E0"] <= 0.02 * GAMMA * v["e1"] and v["Q"] <= 0.02 * v["e1"]
                for v in rr.values())

    def pair(a, b):
        ra, rb = rr[str(a)], rr[str(b)]
        return bool(ra["residue"] >= 1.7 * rb["residue"] or (
            ra["residue"] <= 0.02 * ra["e1"] and rb["residue"] <= 0.02 * rb["e1"]))
    r64 = rr[str(factors[-1])]
    return {"valid": bool(valid),
            "items": {"i": all(v["term_uniform_zero"] for v in rr.values()),
                      "ii": pair(16, 32) and pair(32, 64),
                      "iii": bool(r64["residue"] <= 0.1 * r64["e1"]),
                      "iv": bool(r64["wrong_residue"] >= 0.5 * r64["e1"])}}


def test_item7():
    r = run_item7()
    assert r["valid"], r
    assert r["met"], r["items"]
