"""Gate G2.10 (column identity; stage A): writes ``G2.10.md`` / ``.json``.

Binding text: ``$N3/c2/solver/stageA/GATES_STAGE_A.md``, "G2.10 Column identity"
(quoted verbatim in the result file; the script refuses to run if the quote is not
in the file).  ``boundary.column_deficit(X, h)``: the deficit of the column at
altitude h above X from the ground tables alone.

How each part is evaluated (fixed here, before the run):

(a) For every ground table of ``sky/`` (the nodes of the 2.5-deg grid and of grid B),
    ``column_deficit(node, 0)`` in both modes is ``deficit_lines`` of the node's
    table, bit for bit (``np.array_equal``).
(b) The 15 points of ``sky15/`` with |x|, |y| <= 5 deg (grid 5 x 2.5).  Traced: the
    location deficit of the table at h_ref = 15 km (``assemble3d.location_deficit``
    on the chains of the frozen geometry).  Rebuilt: ``column_deficit(X, 15)`` from
    the h_ref = 0 tables of ``sky/`` on the 2.5-deg grid (81 nodes), mode "draws"
    (every entry keeps the drawn azimuth of the traced table, the same draws), the
    tangent nodes in the tables' convention (``tangent="table"``, as ``sky15/``);
    then ``deficit_chains``.  Measure of the stencil check of G2.4(b)
    (``g2_4b_pre.Field.measure``): per chain, energy bin, nucleon and order 0..8,
    cosine and sine parts (``boundary.fourier_sectors``), |difference| / B0 of that
    bin and nucleon (B0 > 0; no sine part at m = 0).  Pass: the largest entry over
    the 15 points <= 0.001.
    Reported, not gated: the same on grid B (5 x 1.25) and grid A (5 x 2.5); mode
    "sector" (n_q = 8) on the 2.5-deg grid; per point, per chain kind and per
    ground cos Z; the per-sector measure; and, to say where an excess comes from,
    (b1) the interpolation between locations alone at h = 0 (a node of ``sky/``
    rebuilt from its neighbours on a grid that does not contain it, against its
    own table, same measure), (b2) the identity at the level of the verdicts
    (states of the traced tables, sampled with a fixed seed, re-traced as the
    ground lines that ``column_geometry`` names: ``cutoff.trace_gated``), and the
    share of those states whose rebuilt (interpolated) verdict differs from the
    traced one; (b3) the same comparison after a cap average of 5 deg about the
    site (one quadrature of 16 x 32 points for both sides: rebuilt columns at the
    points against the bilinear interpolation of the ``sky15/`` tables there), with
    its control at h = 0 (the cap average on the 2.5-deg grid against grid A, the
    interpolation between locations alone).
(c) A synthetic sky of order m = 1 pointing north (the same in every location's own
    frame) read by the column at 15 km above displaced points (3, 4) and (-6, -2):
    (c1) the arrival azimuth at the ground location against the latitude/longitude
    formulas (independent of ``boundary.geodesic``) on 720 azimuths and every
    inclined ground node, pass <= 1e-6 deg; (c2) through ``column_deficit`` (mode
    "sector", n_q = 64) on uniform synthetic tables (allowed share 0.5 + 0.4
    cos(sector centre)), the phase of order 1 of every ground node against the
    analytic phase of the order 1 of 0.5 - 0.4 cos(phi + delta(phi)), pass
    <= 0.05 deg.
Reported with the gate (the design note's second free check): the share of the cap
deficit (cap of 10 deg, grid B, h_ref = 0: the boundary of ``cap10_B``) carried by
the lines through the point at 15 km above the site that are tangent chains with
h_t < 15 km, by solid angle at that point (all incoming lines through it), the
deficit summed over the bins by number, p + n, order 0.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_10.py [--outdir DIR]
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SKY0 = os.path.join(N3, "c2", "solver", "sky")
SKY15 = os.path.join(N3, "c2", "solver", "sky15")
GATES = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A.md")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.10")
SEED = 20261123
M = 8
H = 15.0
LIMIT_B = 1e-3
LIMIT_C1 = 1e-6
LIMIT_C2 = 0.05
N_TRACE = 1000

GATE = """\
**G2.10 Column identity (gated; step 1 of `c2/solver/DESIGN_NOTE_ALTITUDE.md`).**
`boundary.column_deficit(X, h)`: the deficit of the column at altitude h above X,
built from the ground tables alone.
- (a) h = 0 returns the table of the node bit for bit.
- (b) The columns at 15 km on the points |x|, |y| ≤ 5° of `sky15/`, rebuilt from
  the ground tables of `sky/`, against the traced tables of `sky15/`, in the
  measure of the stencil check of G2.4(b): every entry within 0.001 of B0.
- (c) A synthetic sky of order m = 1 pointing north gives the analytic phase at a
  displaced point.
- If (b) fails, the agent reports where, and whether the interpolation between
  locations (G2.4(a)) or the identity is the cause. The wide tables are not built
  before (a), (b) and (c) pass or the manager has answered.
- Compute: minutes."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cpu():
    t = os.times()
    return t.user + t.system


class Ctx:
    """Geometry, kernel set, group weights, chain weights, B0 and the tables."""

    def __init__(self, log=print):
        import assemble3d as A3
        import boundary as B
        import g2_7

        self.B, self.A3 = B, A3
        self.ry, self.ks, self.ks_sha = g2_7.build_geometry()
        self.gw = B.GroupWeights(self.ks.e_bins, model="GSFG:GH")
        self.nodes = B.line_nodes()
        self.cw = B.chain_weights(self.ry, self.nodes)
        _idx, b0 = A3.b0_rows(self.ks)
        self.b0 = np.asarray(b0, float)
        self.b0t = self.b0.T
        self.ok = self.b0t > 0
        self.dE = np.diff(self.ks.e_bins)
        self.hashes = {}
        self.g25 = B.LocationGrid(2.5, 10.0)
        self.gA = B.LocationGrid((5.0, 2.5), 10.0)
        self.gB = B.LocationGrid((5.0, 1.25), 10.0)
        self.g15 = B.LocationGrid((5.0, 2.5), 15.0)
        self._t0 = {}
        R = self.ry.r_e
        self.chain_desc = [
            (f"ground cos Z {np.cos(np.arcsin(min(b / R, 1.0))):.4f}" if k == 0
             else f"tangent h_t {(b - R) / 1e5:.2f} km")
            for k, b in zip(self.ry.line_kind, self.ry.line_b)]
        self.ground = np.asarray(self.ry.line_kind) == 0
        log("context ready")

    def table0(self, x, y):
        key = (round(x, 6), round(y, 6))
        if key not in self._t0:
            path = self.B.table_path(SKY0, key, 0.0)
            t = self.B.SkyTable.load(path)
            if float(t.h_ref_km) != 0.0 or int(t.seed) != SEED:
                raise SystemExit(f"{path}: h_ref or seed")
            if not all(np.array_equal(t.nodes[k], self.nodes[k]) for k in self.nodes):
                raise SystemExit(f"{path}: line nodes")
            if abs(float(t.xy[0]) - x) > 1e-9 or abs(float(t.xy[1]) - y) > 1e-9:
                raise SystemExit(f"{path}: stored xy")
            self.hashes[path] = sha256(path)
            self._t0[key] = t
        return self._t0[key]

    def tables(self, grid):
        return {p: self.table0(float(grid.x[p]), float(grid.y[p]))
                for p in range(grid.n)}

    def table15(self, x, y):
        path = self.B.table_path(SKY15, (x, y), 15.0)
        t = self.B.SkyTable.load(path)
        if float(t.h_ref_km) != 15.0 or int(t.seed) != SEED:
            raise SystemExit(f"{path}: h_ref or seed")
        self.hashes[path] = sha256(path)
        return t

    def chains(self, D_lines):
        return self.B.deficit_chains(D_lines, self.cw, self.b0)

    def orders(self, Dc):
        c, s = self.B.fourier_sectors(Dc, M, axis=1)
        return np.stack([c, s], 2)                     # (Nl, M+1, 2, nE, 2)

    def measure(self, dF, dD=None):
        """g2_4b_pre.Field.measure, for one location."""
        r = np.where(self.ok, np.abs(dF) / np.where(self.ok, self.b0t, 1.0), 0.0)
        r[:, 0, 1] = 0.0
        i = np.unravel_index(np.argmax(r), r.shape)
        valid = np.broadcast_to(self.ok, r.shape).copy()
        valid[:, 0, 1] = False
        out = {"max": float(r[i]), "rms": float(np.sqrt(np.mean(r[valid] ** 2))),
               "at": {"chain": int(i[0]), "chain_desc": self.chain_desc[i[0]],
                      "order": int(i[1]), "part": "cs"[i[2]], "bin": int(i[3]),
                      "E_GeV": [float(self.ks.e_bins[i[3]]),
                                float(self.ks.e_bins[i[3] + 1])],
                      "nucleon": "pn"[i[4]]},
               "per_order": r.max(axis=(0, 2, 3, 4)).tolist(),
               "ground_chains_max": float(r[self.ground].max()),
               "tangent_chains_max": float(r[~self.ground].max()),
               "per_chain": r.max(axis=(1, 2, 3, 4)).tolist()}
        if dD is not None:
            rs = np.where(self.ok, np.abs(dD) / np.where(self.ok, self.b0t, 1.0), 0.0)
            out["sector_max"] = float(np.nanmax(rs))
            n = (dD * self.dE[None, None, :, None]).sum(2) / (
                self.b0t * self.dE[:, None]).sum(0)
            out["number_max"] = float(np.abs(n).max())
        return out


# ---------------------------------------------------------------- (a)
def part_a(cx):
    B = cx.B
    n, bad = 0, []
    for grid in (cx.g25, cx.gB):
        tabs = cx.tables(grid)
        for p in range(grid.n):
            ref = B.deficit_lines(tabs[p], cx.gw, cx.b0)
            for mode in ("draws", "sector"):
                D = B.column_deficit((grid.x[p], grid.y[p]), 0.0, tabs, grid, cx.gw,
                                     cx.b0, mode=mode)
                n += 1
                if not np.array_equal(D, ref):
                    bad.append((float(grid.x[p]), float(grid.y[p]), mode))
    return {"n_checked": n, "n_tables": len(cx._t0), "not_equal": bad,
            "pass": not bad}


# ---------------------------------------------------------------- (b)
def points_b():
    return [(x, y) for x in (-5.0, 0.0, 5.0) for y in (-5.0, -2.5, 0.0, 2.5, 5.0)]


def rebuilt_vs_traced(cx, grid, mode, pts, n_q=8):
    B = cx.B
    tabs = cx.tables(grid)
    rows = []
    for x, y in pts:
        t15 = cx.table15(x, y)
        Dt = cx.A3.location_deficit(t15, cx.gw, cx.ks, cx.cw)
        Dl = B.column_deficit((x, y), H, tabs, grid, cx.gw, cx.b0, mode=mode,
                              n_q=n_q, tangent="table", seed_table=t15
                              if mode == "draws" else None)
        Dr = cx.chains(Dl)
        m = cx.measure(cx.orders(Dr) - cx.orders(Dt), Dr - Dt)
        pc = m.pop("per_chain")
        rows.append({"x": x, "y": y, **m, "per_chain": pc})
    k = int(np.argmax([r["max"] for r in rows]))
    pc = np.max([r["per_chain"] for r in rows], axis=0)
    for r in rows:
        r.pop("per_chain")
    return {"grid": grid.label(), "mode": mode, "max": rows[k]["max"],
            "worst_point": [rows[k]["x"], rows[k]["y"]], "worst_at": rows[k]["at"],
            "sector_max": max(r["sector_max"] for r in rows),
            "number_max": max(r["number_max"] for r in rows),
            "rms_mean": float(np.mean([r["rms"] for r in rows])),
            "ground_chains_max": max(r["ground_chains_max"] for r in rows),
            "tangent_chains_max": max(r["tangent_chains_max"] for r in rows),
            "per_order": np.max([r["per_order"] for r in rows], axis=0).tolist(),
            "per_chain_max": pc.tolist(), "points": rows}


def interp_alone(cx):
    """(b1) A node rebuilt at h = 0 from a grid that does not contain it."""
    B = cx.B
    out = {}
    cases = {
        # grid B nodes between the 2.5-deg nodes in y (1D interpolation, 2.5 deg)
        "y midpoints from 2.5 grid": (cx.g25, [(x, y) for x in (-5.0, 0.0, 5.0)
                                               for y in (-8.75, -6.25, -3.75, -1.25,
                                                         1.25, 3.75, 6.25, 8.75)]),
        # 2.5-grid nodes between grid A nodes in x (1D interpolation, 5 deg)
        "x midpoints from grid A": (cx.gA, [(x, y) for x in (-7.5, -2.5, 2.5, 7.5)
                                            for y in (-5.0, -2.5, 0.0, 2.5, 5.0)]),
        # 2.5-grid nodes between grid B nodes in x (1D interpolation, 5 deg)
        "x midpoints from grid B": (cx.gB, [(x, y) for x in (-7.5, -2.5, 2.5, 7.5)
                                            for y in (-5.0, -2.5, 0.0, 2.5, 5.0)]),
    }
    for name, (grid, pts) in cases.items():
        tabs = cx.tables(grid)
        rows = []
        for x, y in pts:
            Dl = B.column_deficit((x, y), 0.0, tabs, grid, cx.gw, cx.b0,
                                  mode="sector")
            Dr = cx.chains(Dl)
            Dt = cx.A3.location_deficit(cx.table0(x, y), cx.gw, cx.ks, cx.cw)
            m = cx.measure(cx.orders(Dr) - cx.orders(Dt), Dr - Dt)
            m.pop("per_chain")
            rows.append({"x": x, "y": y, "max": m["max"], "rms": m["rms"],
                         "at": m["at"], "sector_max": m["sector_max"]})
        k = int(np.argmax([r["max"] for r in rows]))
        out[name] = {"grid": grid.label(), "max": rows[k]["max"],
                     "worst": [rows[k]["x"], rows[k]["y"]], "at": rows[k]["at"],
                     "rms_mean": float(np.mean([r["rms"] for r in rows])),
                     "points": rows}
    return out


def identity_verdicts(cx, pts=((0.0, 0.0), (5.0, 5.0)), n=N_TRACE, seed=11):
    """(b2) States of the traced tables re-traced as the ground lines that
    column_geometry names; and the rebuilt verdict against the traced one."""
    import cutoff

    B = cx.B
    tabs = cx.tables(cx.g25)
    kind = cx.nodes["kind"]
    out = []
    for x, y in pts:
        t15 = cx.table15(x, y)
        live = ~t15.never_state & (kind == 0)[:, None, None] & (
            np.asarray(t15.nodes["cosz"]) < 0.999999)[:, None, None]
        idx = np.argwhere(live)
        rng = np.random.default_rng(seed)
        pick = idx[rng.choice(idx.shape[0], n, replace=False)]
        i, j, r = pick[:, 0], pick[:, 1], pick[:, 2]
        az = np.asarray(t15.az, float)
        gx, gy, gaz, _ab = B.column_geometry((x, y), H, cx.nodes, az)
        rs, us = [], []
        for q in range(n):
            one = {k: v[i[q]:i[q] + 1] for k, v in cx.nodes.items()}
            g = B.pos_from_xy(gx[i[q], j[q], r[q]], gy[i[q], j[q], r[q]])[0]
            r0, u0, _nv = B.chain_entry_states(g, one,
                                               np.array([[gaz[i[q], j[q], r[q]]]]))
            rs.append(r0[0, 0])
            us.append(u0[0, 0])
        rs, us = np.array(rs), np.array(us)
        R = np.asarray(t15.R)[i, j, r]
        c0 = cpu()
        a_new, n_tr = cutoff.trace_gated(rs, us, R, 1.0)
        c1 = cpu()
        a15 = np.asarray(t15.allowed)[i, j, r]
        dr = np.linalg.norm(rs - np.asarray(t15.r_inj)[i, j, r], axis=1)
        # the rebuilt verdict of the same entries (draws mode, 2.5-deg grid)
        idw, w, _in = cx.g25.weights_xy(gx[i, j, r], gy[i, j, r])
        sec = np.floor(gaz[i, j, r] / 10.0).astype(int) % 36
        frac = np.zeros(n)
        for c in range(4):
            for q in range(n):
                if w[q, c] > 0:
                    frac[q] += w[q, c] * float(tabs[int(idw[q, c])].allowed[
                        i[q], sec[q], r[q]])
        out.append({"x": x, "y": y, "n_states": int(n), "n_traced": int(n_tr),
                    "trace_cpu_s": c1 - c0,
                    "max_r_inj_diff_cm": float(dr.max()),
                    "verdicts_equal": int(np.sum(a_new == a15)),
                    "rebuilt_differs_gt_half": int(np.sum(np.abs(frac - a15) > 0.5)),
                    "rebuilt_mean_abs_diff": float(np.mean(np.abs(frac - a15)))})
    return out


def cap_points(radius, n_quad):
    """Points and area weights of ``LocationGrid.cap_weights``'s quadrature."""
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    a = np.radians(radius) * 0.5 * (xg + 1.0)
    wa = np.radians(radius) * 0.5 * wg * np.sin(a)
    nb = 2 * n_quad
    b = 2 * np.pi * (np.arange(nb) + 0.5) / nb
    A_, B_ = np.meshgrid(a, b, indexing="ij")
    W = np.repeat(wa[:, None], nb, axis=1).ravel()
    x = (np.degrees(A_) * np.sin(B_)).ravel()
    y = (np.degrees(A_) * np.cos(B_)).ravel()
    return x, y, W / W.sum()


def cap_compare(cx, radius=5.0, n_quad=16):
    """(b3) Cap average of the rebuilt columns against the traced tables."""
    B = cx.B
    x, y, W = cap_points(radius, n_quad)
    tabs = cx.tables(cx.g25)
    Dr = None
    for q in range(x.size):
        d = W[q] * B.column_deficit((x[q], y[q]), H, tabs, cx.g25, cx.gw, cx.b0,
                                    mode="draws")
        Dr = d if Dr is None else Dr + d
    Dr = cx.chains(Dr)
    W15 = cx.g15.cap_weights(radius, n_quad=n_quad)
    Dt = None
    for p in np.flatnonzero(W15):
        d = W15[p] * cx.A3.location_deficit(
            cx.table15(float(cx.g15.x[p]), float(cx.g15.y[p])), cx.gw, cx.ks, cx.cw)
        Dt = d if Dt is None else Dt + d
    m = cx.measure(cx.orders(Dr) - cx.orders(Dt), Dr - Dt)
    m.pop("per_chain")
    # control at h = 0: the same quadrature on the 2.5-deg grid and on grid A
    ctl = []
    for g in (cx.g25, cx.gA):
        Wg = g.cap_weights(radius, n_quad=n_quad)
        D0 = None
        for p in np.flatnonzero(Wg):
            d = Wg[p] * cx.A3.location_deficit(
                cx.table0(float(g.x[p]), float(g.y[p])), cx.gw, cx.ks, cx.cw)
            D0 = d if D0 is None else D0 + d
        ctl.append(D0)
    mc = cx.measure(cx.orders(ctl[0]) - cx.orders(ctl[1]), ctl[0] - ctl[1])
    mc.pop("per_chain")
    # the altitude effect itself on the same cap: traced 15 km against h = 0
    ma = cx.measure(cx.orders(Dt) - cx.orders(ctl[0]))
    ma.pop("per_chain")
    return {"radius_deg": radius, "n_points": int(x.size), "rebuilt_vs_traced": m,
            "control_h0_25_vs_A": mc, "altitude_effect_15_vs_0": ma}


# ---------------------------------------------------------------- (c)
def latlon_final(lat1, lon1, brg, ang):
    p1, l1, t, d = (np.radians(v) for v in (lat1, lon1, brg, ang))
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(t))
    l2 = l1 + np.arctan2(np.sin(t) * np.sin(d) * np.cos(p1),
                         np.cos(d) - np.sin(p1) * np.sin(p2))
    dl = l1 - l2
    back = np.arctan2(np.sin(dl) * np.cos(p1),
                      np.cos(p2) * np.sin(p1) - np.sin(p2) * np.cos(p1) * np.cos(dl))
    return np.degrees(p2), np.degrees(l2), (np.degrees(back) + 180.0) % 360.0


def part_c(cx, pts=((3.0, 4.0), (-6.0, -2.0))):
    B = cx.B
    kind = cx.nodes["kind"]
    gi = np.flatnonzero((kind == 0) & (cx.nodes["cosz"] < 0.999999))
    phi = (np.arange(720) + 0.5) * 0.5
    al = B.column_angle_deg(cx.nodes, H)
    c1, c2 = [], []
    # uniform synthetic tables on the 2.5-deg grid: allowed 0.5 + 0.4 cos(centre)
    g = cx.g25
    cen = np.radians(B.sector_centres())
    tabs = {}
    for p in range(g.n):
        d = B.SkyTable.states((g.x[p], g.y[p]), seed=SEED)
        nn, ns, nr = d["az"].shape
        d["allowed"] = np.broadcast_to((0.5 + 0.4 * np.cos(cen))[None, :, None],
                                       (nn, ns, nr)).copy()
        d["never"] = np.zeros(nn, bool)
        tabs[p] = B.SkyTable(d)
    # a bin with B0 > 0 and the whole nucleon below the last ladder edge
    full = (cx.gw.above[0] == 0) & (cx.b0[0] > 0)
    k = int(np.flatnonzero(full)[0])
    for x, y in pts:
        rh = B.pos_from_xy(x, y)[0]
        lat, lon = np.degrees(np.arcsin(rh[2])), np.degrees(np.arctan2(rh[1], rh[0]))
        gx, gy, gaz, _a = B.column_geometry((x, y), H, cx.nodes,
                                            np.tile(phi, (kind.size, 1)))
        D = B.column_deficit((x, y), H, tabs, g, cx.gw, cx.b0, mode="sector",
                             n_q=64)
        f = D[:, :, k, 0] / cx.b0[0, k]                   # (nn, 36)
        cc, ss = B.fourier_sectors(f, 1, axis=1)
        for i in gi:
            _l2, _o2, fb = latlon_final(lat, lon, phi + 180.0, al[i])
            arr = (fb + 180.0) % 360.0
            dlt = np.degrees(np.angle(np.exp(1j * np.radians(gaz[i] - arr))))
            c1.append(float(np.max(np.abs(dlt))))
            delta = np.angle(np.exp(1j * np.radians(arr - phi)))
            fa = 0.5 - 0.4 * np.cos(np.radians(phi) + delta)
            a1 = 2 * np.mean(fa * np.cos(np.radians(phi)))
            b1 = 2 * np.mean(fa * np.sin(np.radians(phi)))
            ph_a = np.degrees(np.arctan2(b1, -a1))
            ph_t = np.degrees(np.arctan2(ss[i, 1], -cc[i, 1]))
            c2.append({"x": x, "y": y, "cosz": float(cx.nodes["cosz"][i]),
                       "alpha_deg": float(al[i]), "phase_analytic_deg": ph_a,
                       "phase_table_deg": float(ph_t),
                       "diff_deg": float(ph_t - ph_a),
                       "amp_table": float(np.hypot(cc[i, 1], ss[i, 1]))})
    m1 = max(c1)
    m2 = max(abs(r["diff_deg"]) for r in c2)
    return {"c1_max_deg": m1, "c2_max_deg": m2, "c2_rows": c2, "bin_used": k,
            "pass": bool(m1 <= LIMIT_C1 and m2 <= LIMIT_C2)}


# ---------------------------------------------------------------- tangent share
def tangent_share(cx, h=H, n_theta=4000):
    """Share of the cap deficit (cap10_B boundary) on the lines through the point
    at h above the site that are tangent chains with h_t < h, by solid angle."""
    B = cx.B
    grid = cx.gB
    W = grid.cap_weights(10.0)
    D = None
    for p in np.flatnonzero(W):
        t = cx.table0(float(grid.x[p]), float(grid.y[p]))
        x = W[p] * B.deficit_lines(t, cx.gw, cx.b0)
        D = x if D is None else D + x
    num = (D.mean(axis=1) * cx.dE[None, :, None]).sum(axis=(1, 2))   # (nn,)
    R = B.R_EARTH_CM
    rh = R + h * 1e5
    tg = np.degrees(np.arcsin(R / rh))
    th = np.linspace(0.0, 180.0 - tg, n_theta + 1)
    thm = 0.5 * (th[1:] + th[:-1])
    w = np.cos(np.radians(th[:-1])) - np.cos(np.radians(th[1:]))
    val = np.zeros(thm.size)
    band = np.zeros(thm.size, bool)
    for q, t in enumerate(thm):
        s = np.sin(np.radians(t))
        if t < tg:
            sz = min(s * rh / R, 1.0)
            cz = np.sqrt(1 - sz * sz)
            (n0, n1), (a0, a1) = B._node_weights_one(cx.nodes, True, cz, 0.0)
        else:
            ht = (rh * s - R) / 1e5
            (n0, n1), (a0, a1) = B._node_weights_one(cx.nodes, False, 0.0, ht)
            band[q] = True
        val[q] = a0 * num[n0] + a1 * num[n1]
    tot = float(np.sum(val * w))
    return {"h_km": h, "theta_ground_max_deg": float(tg),
            "share_tangent_below_h": float(np.sum((val * w)[band]) / tot),
            "share_solid_angle": float(np.sum(w[band]) / np.sum(w)),
            "share_descending": float(np.sum((val * w)[band & (thm <= 90)]) / tot),
            "share_ascending": float(np.sum((val * w)[band & (thm > 90)]) / tot)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--name", default="G2.10")
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, a.name + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    with open(GATES) as fh:
        if GATE not in fh.read():
            raise SystemExit("the quote of the gate text is not verbatim")
    os.makedirs(a.outdir, exist_ok=True)
    w0, c0 = time.time(), cpu()
    cx = Ctx()
    ra = part_a(cx)
    print("(a)", ra["pass"], flush=True)
    pts = points_b()
    rb = rebuilt_vs_traced(cx, cx.g25, "draws", pts)
    print("(b)", rb["max"], flush=True)
    rep = {"grid B draws": rebuilt_vs_traced(cx, cx.gB, "draws", pts),
           "grid A draws": rebuilt_vs_traced(cx, cx.gA, "draws", pts),
           "2.5 sector": rebuilt_vs_traced(cx, cx.g25, "sector", pts)}
    for v in rep.values():
        v.pop("points")
    b1 = interp_alone(cx)
    b2 = identity_verdicts(cx)
    b3 = cap_compare(cx)
    rc = part_c(cx)
    print("(c)", rc["pass"], flush=True)
    ts = tangent_share(cx)
    pass_b = bool(rb["max"] <= LIMIT_B)
    verdict = "PASS" if (ra["pass"] and pass_b and rc["pass"]) else "FAIL"
    cost = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0,
            "affinity": sorted(os.sched_getaffinity(0))}
    res = {"gate": "G2.10", "verdict": verdict, "a": ra,
           "b": {"pass": pass_b, "limit": LIMIT_B, **rb}, "b_reported": rep,
           "b1_interpolation_alone": b1, "b2_identity_verdicts": b2,
           "b3_cap5": b3, "c": rc,
           "tangent_share": ts, "cost": cost, "ks_sha256": cx.ks_sha,
           "tables_sha256": cx.hashes, "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "boundary_sha256": sha256(os.path.join(_HERE, "..", "boundary.py"))}
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    cz = [d for d in cx.chain_desc]
    pcm = np.array(rb["per_chain_max"])
    top = np.argsort(pcm)[::-1][:6]
    L = ["# Gate G2.10: column identity", "", GATE, "",
         f"## Result: **{verdict}**", "",
         f"- (a) h = 0 on a node, both modes, every table of `sky/` "
         f"({ra['n_tables']} tables, {ra['n_checked']} checks): "
         f"{'bit for bit' if ra['pass'] else 'NOT equal: ' + str(ra['not_equal'])}"
         f" -> **{'PASS' if ra['pass'] else 'FAIL'}**",
         f"- (b) 15 points |x|, |y| <= 5 deg of `sky15/`, rebuilt on the 2.5-deg "
         f"grid of `sky/` (mode draws): largest entry **{rb['max']:.3e}** of B0 "
         f"(limit {LIMIT_B:g}) at point {tuple(rb['worst_point'])}, "
         f"{rb['worst_at']['chain_desc']}, order {rb['worst_at']['order']}"
         f"{rb['worst_at']['part']}, {rb['worst_at']['E_GeV'][0]:.3g}-"
         f"{rb['worst_at']['E_GeV'][1]:.3g} GeV, {rb['worst_at']['nucleon']} -> "
         f"**{'PASS' if pass_b else 'FAIL'}**",
         f"- (c) m = 1 north sky at (3, 4) and (-6, -2), 15 km: (c1) arrival "
         f"azimuth against the latitude/longitude formulas, largest "
         f"{rc['c1_max_deg']:.2e} deg (limit {LIMIT_C1:g}); (c2) phase of order 1 "
         f"through column_deficit against the analytic phase, largest "
         f"{rc['c2_max_deg']:.2e} deg (limit {LIMIT_C2:g}) -> "
         f"**{'PASS' if rc['pass'] else 'FAIL'}**", "",
         "## (b) in detail", "",
         f"Gated case: rms over entries (mean over points) {rb['rms_mean']:.2e}; "
         f"per sector {rb['sector_max']:.2e}; number {rb['number_max']:.2e}; ground "
         f"chains {rb['ground_chains_max']:.2e}, tangent chains "
         f"{rb['tangent_chains_max']:.2e}.", "",
         "Per order (max over points): " + ", ".join(
             f"{v:.1e}" for v in rb["per_order"]), "",
         "Worst chains: " + "; ".join(f"{cz[j]} {pcm[j]:.2e}" for j in top), "",
         "| point | max | rms | at |", "|---|---|---|---|"]
    for r in rb["points"]:
        L.append(f"| ({r['x']:g}, {r['y']:g}) | {r['max']:.2e} | {r['rms']:.1e} | "
                 f"{r['at']['chain_desc']}, {r['at']['order']}{r['at']['part']}, "
                 f"{r['at']['E_GeV'][0]:.3g} GeV, {r['at']['nucleon']} |")
    L += ["", "Reported variants (same 15 points, same measure):", "",
          "| variant | max | per sector | rms mean | worst point |",
          "|---|---|---|---|---|"]
    for k, v in rep.items():
        L.append(f"| {k} | {v['max']:.2e} | {v['sector_max']:.2e} | "
                 f"{v['rms_mean']:.1e} | {tuple(v['worst_point'])} |")
    L += ["", "(b1) Interpolation between locations alone, h = 0 (a node of `sky/` "
          "rebuilt from a grid without it, mode sector, against its own table):", "",
          "| case | grid | max | rms mean | worst node |", "|---|---|---|---|---|"]
    for k, v in b1.items():
        L.append(f"| {k} | {v['grid']} | {v['max']:.2e} | {v['rms_mean']:.1e} | "
                 f"{tuple(v['worst'])} |")
    L += ["", "(b2) Identity at the level of the verdicts (states of the traced "
          "tables, inclined ground nodes, re-traced as the ground lines named by "
          "`column_geometry`):", "",
          "| point | states | verdicts equal | largest r_inj difference [cm] | "
          "rebuilt verdict off by > 0.5 | mean abs(rebuilt - traced) |",
          "|---|---|---|---|---|---|"]
    for r in b2:
        L.append(f"| ({r['x']:g}, {r['y']:g}) | {r['n_states']} | "
                 f"{r['verdicts_equal']} | {r['max_r_inj_diff_cm']:.2e} | "
                 f"{r['rebuilt_differs_gt_half']} | {r['rebuilt_mean_abs_diff']:.3f} |")
    L += ["", f"(b3) Cap of {b3['radius_deg']:g} deg about the site "
          f"({b3['n_points']} quadrature points, the same for both sides), orders "
          f"max / per sector / rms:", "",
          "| comparison | max | per sector | rms | at |", "|---|---|---|---|---|"]
    for k in ("rebuilt_vs_traced", "control_h0_25_vs_A", "altitude_effect_15_vs_0"):
        v = b3[k]
        L.append(f"| {k} | {v['max']:.2e} | {v.get('sector_max', float('nan')):.2e}"
                 f" | {v['rms']:.1e} | {v['at']['chain_desc']}, {v['at']['order']}"
                 f"{v['at']['part']}, {v['at']['E_GeV'][0]:.3g} GeV, "
                 f"{v['at']['nucleon']} |")
    L += ["", "## Tangent chains below 15 km (reported; design note, second free "
          "check)", "",
          f"Lines through the point at {ts['h_km']:g} km above the site (all incoming "
          f"directions, local zenith 0 to {180 - ts['theta_ground_max_deg']:.2f} deg)"
          f": tangent chains with h_t < {ts['h_km']:g} km carry "
          f"**{ts['share_tangent_below_h']:.3f}** of the cap deficit (cap10_B, by "
          f"number, p + n, order 0, solid-angle weight) on "
          f"{ts['share_solid_angle']:.3f} of the solid angle (descending "
          f"{ts['share_descending']:.3f}, ascending {ts['share_ascending']:.3f}).",
          "", f"Cost: {cost['cpu_s'] / 60:.1f} core-min, wall "
          f"{cost['wall_s'] / 60:.1f} min, cores {cost['affinity']}.", "",
          "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}; boundary.py sha256: "
          f"{res['boundary_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
