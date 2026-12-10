"""The term (A) of stage 2 in the solver (G2.16; ``stageA/GATES_STAGE_A_2z.md``;
notes ``stageB/STAGE2_B_DESIGN.md``, ``stageB/STAGE2_SOLVER_NOTE.md``).  Readings
entered: a1 (H with its origin at the emitting point: H is split by the layer of the
emitting segment, as the tangents of stage 1), b2 (the vertical part of P^T grad u at
three radii, interpolated linearly in r), c1 (the orders m +- 1 coupled; H after f_g
of all orders), d1 (the uncollided primaries subtracted), e0 (no rotation).

Conventions (``boundary.arrival_velocity``): a particle arriving with local zenith
cosine c (> 0 down) from the arrival azimuth a (from north through east) moves along
Omega = -(c up + s (cos a N + sin a E)), s = sqrt(1 - c^2).  A tangent of order m,
part "c" or "s", carries cos(m a) or sin(m a).

Pieces
------
:func:`mult_trig`
    A function given by its orders, multiplied by cos a or sin a (orders m -> m +- 1;
    orders above M are dropped).
:func:`vertical_tops`
    The tops of the vertical part for a component (E or N) at a radius r: the top of
    order m of the vector, times -tan(theta_r) and sin a (E) or cos a (N);
    tan(theta_r) = b / sqrt(r^2 - b^2) for a chain of impact b < r (capped at
    ``MU_MIN``), 0 for b >= r.
:func:`uncollided`
    The uncollided part of a tangent field at the nodes: top x exp(-inv_lambda X_c)
    on the species with a top, zero after the ground break.
:func:`source_H`
    The source of H for a component: s sin a (f_E) + c f_r (E), s cos a (f_N) + c f_r
    (N), on the collided part (f - uncollided), at every node.
:func:`run_tangents`
    Tangent solves with optional sources (``dsrc``), node fields (``keep_nodes``) and
    the layered sink tangent.
:func:`radius_weights`
    The weights of the three radii for an altitude (linear in r, flat outside).
"""

import numpy as np

M_ORDER = 8
RADII_KM = (10.0, 30.0, 50.0)
#: the vertical part's cap: chains with local zenith cosine below MU_MIN at the
#: radius take the value at MU_MIN (they are the band of (B), not built here)
MU_MIN = 0.05


def tangent_list(M=M_ORDER):
    return [(0, "c")] + [(m, p) for m in range(1, M + 1) for p in ("c", "s")]


def _put(out, m, p, v):
    if m < 0:
        m, sgn = -m, (1.0 if p == "c" else -1.0)
    else:
        sgn = 1.0
    if m == 0 and p == "s":
        return
    key = (m, p)
    out[key] = out.get(key, 0.0) + sgn * v


def mult_trig(f, trig, M=M_ORDER):
    """{(m, part): array} of a function times cos a (``trig="cos"``) or sin a."""
    out = {}
    for (m, p), v in f.items():
        h = 0.5 * np.asarray(v)
        if trig == "cos":
            if p == "c":    # cos a cos ma
                _put(out, m + 1, "c", h)
                _put(out, m - 1, "c", h)
            else:           # cos a sin ma
                _put(out, m + 1, "s", h)
                _put(out, m - 1, "s", h)
        else:
            if p == "c":    # sin a cos ma = (sin(m+1)a - sin(m-1)a) / 2
                _put(out, m + 1, "s", h)
                _put(out, m - 1, "s", -h)
            else:           # sin a sin ma = (cos(m-1)a - cos(m+1)a) / 2
                _put(out, m - 1, "c", h)
                _put(out, m + 1, "c", -h)
    return {k: v for k, v in out.items() if k[0] <= M}


def tan_theta(rays, r_cm, mu_min=MU_MIN):
    """Per chain: tan of the local zenith at radius r of the chain's line (0 if the
    chain does not reach r; capped at the cosine ``mu_min``)."""
    b = np.asarray(rays.line_b, float)
    ok = b < r_cm
    mu = np.sqrt(np.clip(1.0 - (b / r_cm) ** 2, 0.0, None))
    mu = np.maximum(mu, mu_min)
    return np.where(ok, np.sqrt(np.clip(1.0 - mu ** 2, 0.0, None)) / mu, 0.0)


def vertical_tops(tops, rays, r_cm, comp, M=M_ORDER):
    """{(m, part): (nS, nE, Nl)} of the vertical part of component ``comp`` ("E" or
    "N") at radius r, from the vector's tops {(m, part): (nS, nE, Nl)}:
    -tan(theta_r) x (sin a for E, cos a for N) x the top."""
    t = tan_theta(rays, r_cm)
    scaled = {k: -np.asarray(v) * t[None, None, :] for k, v in tops.items()}
    return mult_trig(scaled, "sin" if comp == "E" else "cos", M)


def radius_weights(h_km, radii_km=RADII_KM):
    """Weights of the radii for an altitude: linear between neighbours, flat
    outside."""
    r = np.asarray(radii_km, float)
    w = np.zeros(r.size)
    if h_km <= r[0]:
        w[0] = 1.0
    elif h_km >= r[-1]:
        w[-1] = 1.0
    else:
        i = int(np.searchsorted(r, h_km) - 1)
        t = (h_km - r[i]) / (r[i + 1] - r[i])
        w[i], w[i + 1] = 1.0 - t, t
    return w


def uncollided(rays, params, top):
    """(nE, nT, N) uncollided part of a tangent field: for every transported species
    with a non-zero top (nS, nE, Nl), top(chain of the node) exp(-inv_lambda X_c)
    (X_c the grammage from the top along the chain), zero after the ground break."""
    top = np.asarray(top)
    nS, nE, _Nl = top.shape
    lam = np.asarray(params["inv_lambda"])          # (nS, nE) [cm2/g]
    line = np.asarray(rays.node_line)
    X = np.asarray(rays.node_Xc)
    after = np.zeros(rays.N, bool)
    for j, c in enumerate(rays._chains):
        br = rays._breaks[j]
        if br is not None and br >= 0:
            after[np.asarray(c[br + 1:], dtype=np.int64)] = True
    return line, X, after, lam, top


def uncollided_field(rays, params, top, T_idx):
    """The field of :func:`uncollided` on the transported species ``T_idx`` (list of
    species indices in the solver's order): (nE, nT, N)."""
    line, X, after, lam, top = uncollided(rays, params, top)
    nE = top.shape[1]
    out = np.zeros((nE, len(T_idx), rays.N))
    for q, s in enumerate(T_idx):
        if not np.any(top[s]):
            continue
        val = top[s][:, line] * np.exp(-lam[s][:, None] * X[None, :])
        out[:, q] = np.where(after[None], 0.0, val)
    return out


def source_H(fH, fr, rays, comp, M=M_ORDER):
    """{(m, part): (nT, nE, N)}: the source of H for component ``comp`` from the
    collided horizontal field fH {(m, part): (nE, nT, N)} (f_E or f_N) and the
    collided vertical field fr {(m, part): (nE, nT, N)} at the same radius:
    -Omega . f = s sin a f_E + s cos a f_N + c f_r (c the node's cosine, > 0 down)."""
    c = np.asarray(rays.node_mu, float)
    s = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    hor = mult_trig({k: np.asarray(v) * s[None, None, :] for k, v in fH.items()},
                    "sin" if comp == "E" else "cos", M)
    out = {}
    for k, v in hor.items():
        out[k] = out.get(k, 0.0) + v
    for k, v in fr.items():
        out[k] = out.get(k, 0.0) + np.asarray(v) * c[None, None, :]
    return {k: np.moveaxis(np.asarray(v), 0, 1) for k, v in out.items()}


def run_tangents(ts, tangents, batch, mask=None, dsrc=None, keep_nodes=False,
                 log=print):
    """Tangent solves of ``tangents`` [(m, part, dtop (nS, nE, Nl))] in batches,
    with optional sources ``dsrc`` {(m, part): (nT, nE, N)} (zero where absent) and
    node fields.  Returns {"tangents", "dI_layers" (K, n, nE, nSk, n_mu0) if mask,
    "dI" (n, nE, nSk, n_mu0), "d_F" (n, nE, nT, N) if keep_nodes, "mu0",
    "timing"}."""
    import solver3d as S3

    import layers as LY

    nodes, mu0 = S3.ground_table_nodes(ts.rays)
    res = {"mu0": mu0, "tangents": [], "dI": [], "dI_layers": [], "d_F": [],
           "timing": []}
    nT, N = ts.sv.nT, ts.rays.N
    nE = ts.sv.nE
    for i in range(0, len(tangents), batch):
        part = tangents[i:i + batch]
        kw = {}
        if dsrc is not None:
            kw["dsrc"] = np.stack([np.asarray(dsrc.get((t[0], t[1]),
                                                       np.zeros((nT, nE, N))))
                                   for t in part])
        out = ts.solve(np.stack([t[2] for t in part]), [t[0] for t in part], **kw)
        I, dI = S3.sink_tangent(ts.sv, out["emis"], out["d_emis"])
        res["dI"].append(np.asarray(dI)[:, :, :, nodes])
        if mask is not None:
            res["dI_layers"].append(LY.sink_tangent_layered(
                ts.sv, out["emis"], out["d_emis"], mask, nodes))
        if keep_nodes:
            res["d_F"].append(np.asarray(out["d_F"]))
        res["tangents"] += [(t[0], t[1]) for t in part]
        res["timing"].append(dict(out["timing"], batch=len(part)))
        log(f"batch {i // batch}: {[(t[0], t[1]) for t in part]}, "
            f"{out['timing']['cpu_s'] / 60:.1f} core-min")
    res["dI"] = np.concatenate(res["dI"], axis=0)
    res["dI_layers"] = (np.concatenate(res["dI_layers"], axis=1) if mask is not None
                        else None)
    res["d_F"] = np.concatenate(res["d_F"], axis=0) if keep_nodes else None
    return res
