"""G2.4(b), the checks before the solves (no solve): ``GATES.md``, entry of
2026-11-30, section 3, and the flat-shift estimate of its section 2.

Subcommands, each writing one result pair in ``OUTDIR`` (default
``$N3/c2/solver/gates/G2.4b_pre``) and refusing to overwrite:

``tables`` (``tables.md`` / ``.json``): the tables at h_ref = 15 km against those at
h_ref = 0 at the common nodes: (i) the tangent line nodes, (ii) the vertical ground
node, bit for bit (draws, injection states, verdicts); (iii) for inclined ground
nodes, that the line attached at 15 km above P is the ground line through the point
at the angle alpha(c) from P against the arrival direction (entry states).

``stencil`` (``stencil.md`` / ``.json``):

1. The design's first check (reported): the cap deficit at 15 km (shift 0 and the
   shifts of the test directions) against the cap deficit at h_ref = 0, both on
   grid A, in units of the no-cutoff boundary.
2. The stencil check (limit 0.001): test displacements alpha(c) for c = 0, 0.05,
   0.1, 0.15, 0.25, 0.5 towards the azimuths 15, 45, ..., 345 deg; per test the cap
   deficit built directly with that shift against its interpolation from the
   stencil.  Measure ("the deficit as the solver receives it"): per chain, energy
   bin, nucleon and order 0 to 8, cosine and sine parts (``boundary.fourier_sectors``
   as in ``assemble3d.order_tangents``), the largest |difference| divided by the
   no-cutoff boundary B0 of that bin and nucleon.  Reported next to it: the same per
   sector before the Fourier sum; the rms of the same quantity over the entries
   (chains x orders and parts x bins with B0 > 0 x nucleons); the error of the
   nucleon boundary summed over the bins by number (sum_k dD_k dE_k / sum_k B0_k
   dE_k, per chain, sector and nucleon); the ratio of the stencil's error to the
   altitude effect itself (deficit at shift d minus deficit at shift 0, same
   measure).  Evaluated for the six shifts of the gate and for candidate stencils
   (``CANDIDATES``), each with the polynomial space it interpolates in (square
   Vandermonde matrix, rank and condition number: ``shift_cells.is_unisolvent``).
3. The flat-shift estimate (section 2): per test direction, the cap deficit with
   the flat shift d of ``LocationGrid.cap_weights`` against the cap deficit whose
   points are displaced on the sphere, in the frame of each cap point (the point at
   the angle alpha along the arrival azimuth of that point), (a) for the position
   only and (b) with the rotation of the local frame between the cap point and the
   displaced point (the arrival azimuth of the line there: a phase of the orders).

The deficit is linear in the location weights, so every compared quantity is
``sum_P dW_P D_P`` with the 91 location deficits D_P of the tables at 15 km
(``assemble3d.location_deficit`` on the chains of the frozen geometry).

``rotation`` (``$N3/c2/solver/gates/G2.4b_rot/rotation.md`` / ``.json``; addition of
2026-11-30): what the single delta of the site (the rotation of V_A^rot) leaves out
against the delta of every cap point, at the boundary (:func:`rotation_spread`).

Usage::

    taskset -c 12-15 $PY tools/cascade3d/gates/g2_4b_pre.py rotation
    taskset -c 12-15 $PY tools/cascade3d/gates/g2_4b_pre.py tables
    taskset -c 12-15 $PY tools/cascade3d/gates/g2_4b_pre.py stencil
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

import shift_cells as SC  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SKY0 = os.path.join(N3, "c2", "solver", "sky")
SKY15 = os.path.join(N3, "c2", "solver", "sky15")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.4b_pre")
OUTDIR_ROT = os.path.join(N3, "c2", "solver", "gates", "G2.4b_rot")
SEED = 20261123
CAP = 10.0
M = 8
LIMIT = 1e-3
TEST_C = (0.0, 0.05, 0.1, 0.15, 0.25, 0.5)
TEST_AZ = tuple(15.0 + 30.0 * k for k in range(12))

Q = "1,x,y,xx,yy,xy"
#: candidate stencils: name -> (shifts [deg], space, note)
CANDIDATES = {
    "a: six (gate)": (SC.SIX, Q, "quadratic"),
    "b: six + (0,+-2)": (
        SC.SIX + ((0.0, 2.0), (0.0, -2.0)),
        Q + ",yyy,yyyy",
        "quadratic + y^3, y^4",
    ),
    "c: six + (0,+-2) + (+-2,0)": (
        SC.SIX + ((0.0, 2.0), (0.0, -2.0), (2.0, 0.0), (-2.0, 0.0)),
        Q + ",yyy,yyyy,xxx,xxxx",
        "quadratic + y^3, y^4, x^3, x^4",
    ),
    "d1: (0,0),(0,+-2),(0,+-4),(4,0)": (
        ((0.0, 0.0), (0.0, 2.0), (0.0, -2.0), (0.0, 4.0), (0.0, -4.0), (4.0, 0.0)),
        "1,y,yy,yyy,yyyy,x",
        "quartic in y, linear in x, no cross term",
    ),
    "d2: (0,0),(0,+-2),(0,+-4),(-4,0)": (
        ((0.0, 0.0), (0.0, 2.0), (0.0, -2.0), (0.0, 4.0), (0.0, -4.0), (-4.0, 0.0)),
        "1,y,yy,yyy,yyyy,x",
        "quartic in y, linear in x, no cross term",
    ),
    "d3: (0,0),(+-4,0),(0,+-4),(0,2)": (
        ((0.0, 0.0), (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0), (0.0, 2.0)),
        "1,x,y,xx,yy,yyy",
        "cross term dropped, cubic in y",
    ),
    "d4: (0,0),(+-4,0),(0,+-2),(0,4)": (
        ((0.0, 0.0), (4.0, 0.0), (-4.0, 0.0), (0.0, 2.0), (0.0, -2.0), (0.0, 4.0)),
        "1,x,y,xx,yy,yyy",
        "cross term dropped, cubic in y",
    ),
    "e1: (0,0),(+-4,0),(0,+-2),(0,+-4)": (
        (
            (0.0, 0.0),
            (4.0, 0.0),
            (-4.0, 0.0),
            (0.0, 2.0),
            (0.0, -2.0),
            (0.0, 4.0),
            (0.0, -4.0),
        ),
        "1,x,xx,y,yy,yyy,yyyy",
        "quadratic in x, quartic in y, no cross " "term",
    ),
    "e2: 3 x 3, {-4,0,4}^2": (
        tuple((float(x), float(y)) for x in (-4, 0, 4) for y in (-4, 0, 4)),
        "1,x,xx,y,yy,xy,xxy,xyy,xxyy",
        "biquadratic",
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_pair(outdir, name, lines, res):
    os.makedirs(outdir, exist_ok=True)
    md, js = (os.path.join(outdir, name + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def geodesic(r0, az_deg, ang_deg):
    """Point at the angle ``ang_deg`` from the unit position ``r0`` along the
    bearing ``az_deg`` (local frame of r0), and the forward bearing there [deg]."""
    import boundary as B

    up, north, east = (v[0] for v in B.local_frame(np.asarray(r0)[None]))
    a, g = np.radians(az_deg), np.radians(ang_deg)
    t = np.cos(a) * north + np.sin(a) * east
    p = np.cos(g) * up + np.sin(g) * t
    tp = -np.sin(g) * up + np.cos(g) * t
    _u, n2, e2 = (v[0] for v in B.local_frame(p[None]))
    return p, np.degrees(np.arctan2(tp @ e2, tp @ n2))


def cmd_tables(a):
    import boundary as B

    g0 = B.LocationGrid((5.0, 2.5), 10.0)
    g15 = B.LocationGrid((5.0, 2.5), 15.0)
    nodes = B.line_nodes()
    kind = nodes["kind"]
    ti = np.flatnonzero(kind == 1)
    iv = int(np.flatnonzero((kind == 0) & (nodes["cosz"] == 1.0))[0])
    rows, hashes = [], {}
    for p in range(g15.n):
        path = B.table_path(SKY15, (g15.x[p], g15.y[p]), 15.0)
        t = B.SkyTable.load(path)
        g15.check_table(t, p)
        if (
            float(t.h_ref_km) != 15.0
            or int(t.seed) != SEED
            or not all(np.array_equal(t.nodes[k], nodes[k]) for k in nodes)
        ):
            raise SystemExit(f"{path}: h_ref, seed or line nodes")
        hashes[path] = sha256(path)
    for p in range(g0.n):
        x, y = g0.x[p], g0.y[p]
        t0 = B.SkyTable.load(B.table_path(SKY0, (x, y), 0.0))
        t1 = B.SkyTable.load(B.table_path(SKY15, (x, y), 15.0))
        same_draw = np.array_equal(t0.az, t1.az) and np.array_equal(t0.R, t1.R)
        r = {
            "x": float(x),
            "y": float(y),
            "draws_equal": bool(same_draw),
            "tangent_states_equal": bool(
                np.array_equal(t0.r_inj[ti], t1.r_inj[ti])
                and np.array_equal(t0.u[ti], t1.u[ti])
            ),
            "tangent_allowed_equal": bool(
                np.array_equal(t0.allowed[ti], t1.allowed[ti])
            ),
            "vertical_u_equal": bool(np.array_equal(t0.u[iv], t1.u[iv])),
            "vertical_r_inj_max_diff_cm": float(
                np.abs(t0.r_inj[iv] - t1.r_inj[iv]).max()
            ),
            "vertical_allowed_equal": bool(
                np.array_equal(t0.allowed[iv], t1.allowed[iv])
            ),
            "vertical_allowed_n_diff": int(np.sum(t0.allowed[iv] != t1.allowed[iv])),
            "ground_allowed_fraction_0": float(t0.allowed[kind == 0].mean()),
            "ground_allowed_fraction_15": float(t1.allowed[kind == 0].mean()),
        }
        rows.append(r)
    # (iii) the 15 km line over P is the ground line through P displaced by -d
    geo = []
    for x, y in ((0.0, 0.0), (10.0, -5.0), (-15.0, 12.5)):
        rp = B.pos_from_xy(x, y)[0]
        for ic in np.flatnonzero((kind == 0) & (nodes["cosz"] < 0.99)):
            c = float(nodes["cosz"][ic])
            for az in (15.0, 100.0, 250.0):
                one = {k: v[ic : ic + 1] for k, v in nodes.items()}
                r15, u15, _n = B.chain_entry_states(rp, one, np.array([[az]]), 15.0)
                al = float(SC.alpha_deg(c))
                # ground point: from P against the arrival direction (bearing az+180)
                q, fwd = geodesic(rp, az + 180.0, al)
                az_q = (fwd + 180.0) % 360.0  # arrival azimuth at the ground point
                r0, u0, _n = B.chain_entry_states(q, one, np.array([[az_q]]), 0.0)
                xq, yq = B.xy_of(q[None])
                geo.append(
                    {
                        "P": [x, y],
                        "cosz": c,
                        "az": az,
                        "alpha_deg": al,
                        "r_inj_max_diff_cm": float(np.abs(r15 - r0).max()),
                        "u_max_diff": float(np.abs(u15 - u0).max()),
                        "ground_point_xy": [float(xq[0]), float(yq[0])],
                        "flat_P_minus_d": [
                            x - al * np.sin(np.radians(az)),
                            y - al * np.cos(np.radians(az)),
                        ],
                        "arrival_az_at_ground_deg": float(az_q),
                    }
                )
    worst_r = max(g["r_inj_max_diff_cm"] for g in geo)
    worst_u = max(g["u_max_diff"] for g in geo)
    res = {
        "n_tables_15": g15.n,
        "common_nodes": rows,
        "geometry": geo,
        "tables_sha256": hashes,
        "command": " ".join(sys.argv),
        "script_sha256": sha256(os.path.abspath(__file__)),
    }
    n = len(rows)
    L = [
        "# G2.4(b) before the solves: the tables at h_ref = 15 km",
        "",
        f"{g15.n} tables in `{SKY15}` (h_ref 15, seed {SEED}, line nodes of "
        "`boundary.line_nodes`, stored xy = node: all checked).",
        "",
        f"## (i), (ii) Against the h_ref = 0 tables at the {n} nodes of grid A",
        "",
        f"- draws (az, R) equal: {sum(r['draws_equal'] for r in rows)}/{n}",
        f"- tangent line nodes ({ti.size}): injection states bit for bit "
        f"{sum(r['tangent_states_equal'] for r in rows)}/{n}, verdicts bit for "
        f"bit {sum(r['tangent_allowed_equal'] for r in rows)}/{n}",
        f"- vertical ground node: velocity bit for bit "
        f"{sum(r['vertical_u_equal'] for r in rows)}/{n}; injection point "
        f"largest difference "
        f"{max(r['vertical_r_inj_max_diff_cm'] for r in rows):.3g} cm; verdicts "
        f"bit for bit {sum(r['vertical_allowed_equal'] for r in rows)}/{n} "
        f"(states that differ: "
        f"{sum(r['vertical_allowed_n_diff'] for r in rows)} of "
        f"{n * 36 * 31})",
        "",
        "## (iii) The line at 15 km over P is the ground line through P - d",
        "",
        f"{len(geo)} cases (P in (0,0), (10,-5), (-15,12.5); every inclined "
        "ground node; azimuths 15, 100, 250): ground point at the angle "
        "alpha(c) from P on the great circle against the arrival direction, "
        "arrival azimuth there from the great circle.",
        f"- largest |r_inj(15 km over P) - r_inj(ground line at that point)|: "
        f"{worst_r:.3g} cm; largest velocity difference {worst_u:.3g}",
        "",
        "Command: `" + res["command"] + "`",
        "",
        f"Script sha256: {res['script_sha256']}",
    ]
    write_pair(a.outdir, "tables", L, res)


# ---------------------------------------------------------------------------
# stencil
# ---------------------------------------------------------------------------
class Field:
    """The 91 location deficits at 15 km (sectors and orders) and the measures."""

    def __init__(self, sky=SKY15, h_ref=15.0, half_width=15.0, cap=CAP, log=print):
        import assemble3d as A3
        import boundary as B
        import g2_7

        self.B, self.A3 = B, A3
        ry, ks, sha = g2_7.build_geometry()
        self.ry, self.ks, self.ks_sha = ry, ks, sha
        self.gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
        self.nodes = B.line_nodes()
        self.cw = B.chain_weights(ry, self.nodes)
        _idx, b0 = A3.b0_rows(ks)
        self.b0 = np.asarray(b0, float)  # (2, nE)
        self.b0t = self.b0.T  # (nE, 2)
        self.ok = self.b0t > 0
        self.dE = np.diff(ks.e_bins)
        self.N0 = (self.b0t * self.dE[:, None]).sum(0)  # (2,)
        self.cap = cap
        self.g15 = B.LocationGrid((5.0, 2.5), half_width)
        self.g0 = B.LocationGrid((5.0, 2.5), 10.0)
        self.hashes = {}
        D = []
        for p in range(self.g15.n):
            path = B.table_path(sky, (self.g15.x[p], self.g15.y[p]), h_ref)
            t = B.SkyTable.load(path)
            self.g15.check_table(t, p)
            if float(t.h_ref_km) != h_ref or int(t.seed) != SEED:
                raise SystemExit(f"{path}: h_ref or seed")
            self.hashes[path] = sha256(path)
            D.append(A3.location_deficit(t, self.gw, ks, self.cw))
        self.D = np.array(D)  # (91, Nl, 36, nE, 2)
        c, s = B.fourier_sectors(self.D, M, axis=2)  # (91, Nl, M+1, nE, 2)
        self.F = np.stack([c, s], 3)  # (91, Nl, M+1, 2, nE, 2)
        # smooth part of the location dependence: least-squares cubic in (x, y)
        # over the nodes, entry by entry (hat matrix H); rough part F - H F
        X = np.stack(
            [self.g15.x**i * self.g15.y**j for i in range(4) for j in range(4 - i)],
            1,
        ) / 10.0 ** np.array([i + j for i in range(4) for j in range(4 - i)])
        self.H = X @ np.linalg.pinv(X)
        self.Fs = np.tensordot(self.H, self.F, axes=(1, 0))
        W0 = self.g0.cap_weights(cap)
        D0 = None
        for p in np.flatnonzero(W0):
            path = B.table_path(SKY0, (self.g0.x[p], self.g0.y[p]), 0.0)
            t = B.SkyTable.load(path)
            self.g0.check_table(t, p)
            self.hashes[path] = sha256(path)
            x = W0[p] * A3.location_deficit(t, self.gw, ks, self.cw)
            D0 = x if D0 is None else D0 + x
        self.D0cap = D0
        c, s = B.fourier_sectors(D0, M, axis=1)
        self.F0cap = np.stack([c, s], 2)
        self._W = {}
        kinds = ry.line_kind
        R = ry.r_e
        self.chain_desc = [
            (
                f"ground cos Z {np.cos(np.arcsin(min(b / R, 1.0))):.4f}"
                if k == 0
                else f"tangent h_t {(b - R) / 1e5:.2f} km"
            )
            for k, b in zip(kinds, ry.line_b)
        ]
        self.ground = np.asarray(kinds) == 0
        log(f"field: {self.g15.n} tables, D {self.D.shape}")

    def W(self, shift):
        key = (round(float(shift[0]), 12), round(float(shift[1]), 12))
        if key not in self._W:
            self._W[key] = self.g15.cap_weights(self.cap, shift=key)
        return self._W[key]

    def edge_share(self, dW, centre):
        """sum |dW| and the share of it on nodes within one cell diagonal of the
        edge of the cap centred at ``centre`` (map coordinates, flat)."""
        dist = np.hypot(self.g15.x - centre[0], self.g15.y - centre[1])
        diag = float(np.hypot(*self.g15.spacing_xy))
        edge = np.abs(dist - self.cap) <= diag
        tot = float(np.abs(dW).sum())
        return tot, float(np.abs(dW[edge]).sum() / tot) if tot > 0 else 0.0

    def orders_of(self, dW):
        return np.tensordot(dW, self.F, axes=(0, 0))  # (Nl, M+1, 2, nE, 2)

    def sectors_of(self, dW):
        return np.tensordot(dW, self.D, axes=(0, 0))  # (Nl, 36, nE, 2)

    def measure(self, Fd, Dd=None):
        """Gated measure and the reported ones of an order field ``Fd`` (and its
        sector field ``Dd``)."""
        r = np.where(self.ok, np.abs(Fd) / np.where(self.ok, self.b0t, 1.0), 0.0)
        r[:, 0, 1] = 0.0  # no sine part at m = 0
        i = np.unravel_index(np.argmax(r), r.shape)
        valid = np.broadcast_to(self.ok, r.shape).copy()
        valid[:, 0, 1] = False
        out = {
            "max": float(r[i]),
            "rms": float(np.sqrt(np.mean(r[valid] ** 2))),
            "at": {
                "chain": int(i[0]),
                "chain_desc": self.chain_desc[i[0]],
                "order": int(i[1]),
                "part": "cs"[i[2]],
                "bin": int(i[3]),
                "E_GeV": [float(self.ks.e_bins[i[3]]), float(self.ks.e_bins[i[3] + 1])],
                "nucleon": "pn"[i[4]],
            },
            "per_order": r.max(axis=(0, 2, 3, 4)).tolist(),
            "ground_chains_max": float(r[self.ground].max()),
            "tangent_chains_max": float(r[~self.ground].max()),
        }
        if Dd is not None:
            rs = np.where(self.ok, np.abs(Dd) / np.where(self.ok, self.b0t, 1.0), 0.0)
            out["sector_max"] = float(rs.max())
            n = (Dd * self.dE[None, None, :, None]).sum(2) / self.N0  # (Nl, 36, 2)
            out["number_max"] = float(np.abs(n).max())
            per_chain = np.abs(n).max(axis=(1, 2))
            j = int(np.argmax(per_chain))
            out["number_worst_chain"] = {
                "chain": j,
                "desc": self.chain_desc[j],
                "value": float(per_chain[j]),
            }
            out["number_per_chain"] = per_chain.tolist()
        return out


def tests():
    out = []
    for c in TEST_C:
        for az in TEST_AZ:
            out.append((c, az, SC.displacement(c, az)))
    return out


def run_candidate(f, shifts, space_txt):
    space = SC.parse_space(space_txt)
    sh = np.array(shifts, float)
    ok, cond = SC.is_unisolvent(sh, space)
    res = {
        "shifts": sh.tolist(),
        "space": space_txt,
        "n": len(shifts),
        "unisolvent": ok,
        "cond": cond,
    }
    if not ok:
        return res
    Ws = np.array([f.W(s) for s in sh])
    W0 = f.W((0.0, 0.0))
    per = []
    for c, az, d in tests():
        w = SC.interp_weights(sh, space, d)
        dW = f.W(d) - w @ Ws
        m = f.measure(f.orders_of(dW), f.sectors_of(dW))
        alt = f.measure(f.orders_of(f.W(d) - W0))
        m.pop("number_per_chain")
        Fsm = np.tensordot(dW, f.Fs, axes=(0, 0))
        m["smooth_part_max"] = f.measure(Fsm)["max"]
        m["rough_part_max"] = f.measure(f.orders_of(dW) - Fsm)["max"]
        m["sum_abs_dW"], m["edge_share_dW"] = f.edge_share(dW, d)
        per.append(
            {
                "cosz": c,
                "az": az,
                "d": d.tolist(),
                **m,
                "altitude_effect_max": alt["max"],
                "ratio_to_altitude_effect": (
                    m["max"] / alt["max"] if alt["max"] > 0 else 0.0
                ),
            }
        )
    k = int(np.argmax([p["max"] for p in per]))
    res.update(
        {
            "max": per[k]["max"],
            "worst_test": {
                kk: per[k][kk] for kk in ("cosz", "az", "d", "at", "per_order")
            },
            "sector_max": max(p["sector_max"] for p in per),
            "rms_max": max(p["rms"] for p in per),
            "rms_mean": float(np.mean([p["rms"] for p in per])),
            "number_max": max(p["number_max"] for p in per),
            "ratio_max": max(p["ratio_to_altitude_effect"] for p in per),
            "max_per_cosz": {
                str(c): max(p["max"] for p in per if p["cosz"] == c) for c in TEST_C
            },
            "ground_chains_max": max(p["ground_chains_max"] for p in per),
            "tangent_chains_max": max(p["tangent_chains_max"] for p in per),
            "smooth_part_max": max(p["smooth_part_max"] for p in per),
            "rough_part_max": max(p["rough_part_max"] for p in per),
            "worst_test_sum_abs_dW": per[k]["sum_abs_dW"],
            "worst_test_edge_share_dW": per[k]["edge_share_dW"],
            "pass": bool(per[k]["max"] <= LIMIT),
            "tests": per,
        }
    )
    return res


def first_check(f):
    """Cap deficit at 15 km (shift 0 and d) against h_ref = 0 (grid A)."""
    out = []
    W0 = f.W((0.0, 0.0))
    for c, az, d in [(None, None, np.zeros(2))] + tests():
        W = W0 if c is None else f.W(d)
        Dd = f.sectors_of(W) - f.D0cap
        Fd = f.orders_of(W) - f.F0cap
        m = f.measure(Fd, Dd)
        nchain = m.pop("number_per_chain")
        out.append(
            {
                "cosz": c,
                "az": az,
                "d": d.tolist(),
                **m,
                "number_per_chain_top": sorted(
                    [(v, f.chain_desc[j]) for j, v in enumerate(nchain)], reverse=True
                )[:5],
            }
        )
    return out


def flat_shift(f, n_quad=100):
    """Flat shift against the displacement on the sphere in each cap point's frame."""
    B = f.B
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    a = np.radians(f.cap) * 0.5 * (xg + 1.0)
    wa = np.radians(f.cap) * 0.5 * wg * np.sin(a)
    nb = 2 * n_quad
    b = 2 * np.pi * (np.arange(nb) + 0.5) / nb
    A_, B_ = np.meshgrid(a, b, indexing="ij")
    WA = (np.repeat(wa[:, None], nb, axis=1) * (2 * np.pi / nb)).ravel()
    xq = (np.degrees(A_) * np.sin(B_)).ravel()
    yq = (np.degrees(A_) * np.cos(B_)).ravel()
    rq = B.pos_from_xy(xq, yq)
    up, north, east = B.local_frame(rq)
    m = np.arange(M + 1)
    out = []
    for c, az, d in tests():
        al = np.radians(float(SC.alpha_deg(c)))
        ph = np.radians(az)
        t = np.cos(ph) * north + np.sin(ph) * east
        p = np.cos(al) * up + np.sin(al) * t
        tp = -np.sin(al) * up + np.cos(al) * t
        _u, n2, e2 = B.local_frame(p)
        fwd = np.arctan2(np.einsum("ij,ij->i", tp, e2), np.einsum("ij,ij->i", tp, n2))
        delta = np.angle(np.exp(1j * (fwd - ph)))  # rotation of the frame
        xp, yp = B.xy_of(p)
        idx, w, inside = f.g15.weights_xy(xp, yp)
        if not np.all(inside):
            raise SystemExit("displaced cap leaves the grid")
        pos_err = np.hypot(xp - (xq + d[0]), yp - (yq + d[1]))
        Wpos = np.zeros(f.g15.n)
        np.add.at(Wpos, idx.ravel(), (w * WA[:, None]).ravel())
        Wpos /= WA.sum()
        Wflat = f.W(d)
        # with the rotation: D_P(phi + delta): orders c' = c cos(m delta) + s sin,
        # s' = s cos(m delta) - c sin
        cm = np.cos(m[None] * delta[:, None])  # (nq, M+1)
        sm = np.sin(m[None] * delta[:, None])
        Ac = np.zeros((f.g15.n, M + 1))
        As = np.zeros((f.g15.n, M + 1))
        ww = w * WA[:, None] / WA.sum()  # (nq, 4)
        for k in range(4):
            np.add.at(Ac, idx[:, k], ww[:, k : k + 1] * cm)
            np.add.at(As, idx[:, k], ww[:, k : k + 1] * sm)
        Fc, Fs = f.F[:, :, :, 0], f.F[:, :, :, 1]  # (91, Nl, M+1, nE, 2)
        rc = np.einsum("pm,plmkx->lmkx", Ac, Fc) + np.einsum("pm,plmkx->lmkx", As, Fs)
        rs = np.einsum("pm,plmkx->lmkx", Ac, Fs) - np.einsum("pm,plmkx->lmkx", As, Fc)
        Frot = np.stack([rc, rs], 2)
        Fflat = f.orders_of(Wflat)
        mp = f.measure(f.orders_of(Wpos - Wflat), f.sectors_of(Wpos - Wflat))
        mr = f.measure(Frot - Fflat)
        alt = f.measure(f.orders_of(Wflat - f.W((0.0, 0.0))))
        mp.pop("number_per_chain")
        out.append(
            {
                "cosz": c,
                "az": az,
                "d": d.tolist(),
                "position_err_deg_max": float(pos_err.max()),
                "rotation_deg_max": float(np.degrees(np.abs(delta).max())),
                "position_only": mp,
                "with_rotation": mr,
                "altitude_effect_max": alt["max"],
            }
        )
    return out


def rotate_orders(F, delta):
    """Orders (Nl, M+1, 2, nE, 2) of the field read at phi + delta [rad] (one angle):
    c' = c cos(m delta) + s sin(m delta), s' = s cos(m delta) - c sin(m delta)."""
    m = np.arange(F.shape[1])[None, :, None, None]
    cm, sm = np.cos(m * delta), np.sin(m * delta)
    c, s = F[:, :, 0], F[:, :, 1]
    return np.stack([c * cm + s * sm, s * cm - c * sm], 2)


def rotation_spread(f, n_quad=100):
    """What the single delta of the site leaves out (addition of 2026-11-30): per
    test direction, the cap deficit with the rotation of every cap point's own frame
    (the direct construction of :func:`flat_shift`) against the same cap deficit
    rotated once by the site's delta (``shift_cells.frame_rotation_deg``); both at
    the exact displaced positions.  Also the full difference between the direct
    construction and the boundary of V_A^rot (flat shift, rotated once by the site's
    delta).  Sectors: synthesised from the orders 0..M (``boundary.synth_sectors``).
    """
    B = f.B
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    a = np.radians(f.cap) * 0.5 * (xg + 1.0)
    wa = np.radians(f.cap) * 0.5 * wg * np.sin(a)
    nb = 2 * n_quad
    b = 2 * np.pi * (np.arange(nb) + 0.5) / nb
    A_, B_ = np.meshgrid(a, b, indexing="ij")
    WA = (np.repeat(wa[:, None], nb, axis=1) * (2 * np.pi / nb)).ravel()
    xq = (np.degrees(A_) * np.sin(B_)).ravel()
    yq = (np.degrees(A_) * np.cos(B_)).ravel()
    rq = B.pos_from_xy(xq, yq)
    up, north, east = B.local_frame(rq)
    m = np.arange(M + 1)
    W0 = f.W((0.0, 0.0))

    def meas(Fd):
        Dd = B.synth_sectors(Fd[:, :, 0], Fd[:, :, 1], axis=1)
        r = f.measure(Fd, Dd)
        r.pop("number_per_chain")
        return r

    out = []
    for c, az, d in tests():
        al_deg = float(SC.alpha_deg(c))
        al = np.radians(al_deg)
        ph = np.radians(az)
        t = np.cos(ph) * north + np.sin(ph) * east
        p = np.cos(al) * up + np.sin(al) * t
        tp = -np.sin(al) * up + np.cos(al) * t
        _u, n2, e2 = B.local_frame(p)
        fwd = np.arctan2(np.einsum("ij,ij->i", tp, e2), np.einsum("ij,ij->i", tp, n2))
        delta = np.angle(np.exp(1j * (fwd - ph)))
        d_site = float(np.radians(SC.frame_rotation_deg(al_deg, az)))
        xp, yp = B.xy_of(p)
        idx, w, inside = f.g15.weights_xy(xp, yp)
        if not np.all(inside):
            raise SystemExit("displaced cap leaves the grid")
        Wpos = np.zeros(f.g15.n)
        np.add.at(Wpos, idx.ravel(), (w * WA[:, None]).ravel())
        Wpos /= WA.sum()
        cm = np.cos(m[None] * delta[:, None])
        sm = np.sin(m[None] * delta[:, None])
        Ac = np.zeros((f.g15.n, M + 1))
        As = np.zeros((f.g15.n, M + 1))
        ww = w * WA[:, None] / WA.sum()
        for k in range(4):
            np.add.at(Ac, idx[:, k], ww[:, k : k + 1] * cm)
            np.add.at(As, idx[:, k], ww[:, k : k + 1] * sm)
        Fc, Fs = f.F[:, :, :, 0], f.F[:, :, :, 1]
        rc = np.einsum("pm,plmkx->lmkx", Ac, Fc) + np.einsum("pm,plmkx->lmkx", As, Fs)
        rs = np.einsum("pm,plmkx->lmkx", Ac, Fs) - np.einsum("pm,plmkx->lmkx", As, Fc)
        F_rotQ = np.stack([rc, rs], 2)
        F_pos = f.orders_of(Wpos)
        F_rotS = rotate_orders(F_pos, d_site)
        F_flat = f.orders_of(f.W(d))
        F_varot = rotate_orders(F_flat, d_site)
        spread = meas(F_rotQ - F_rotS)
        rot_eff = meas(F_rotQ - F_pos)
        alt = meas(F_flat - f.orders_of(W0))
        total = meas(F_rotQ - F_varot)
        dq = np.degrees(delta)
        out.append(
            {
                "cosz": c,
                "az": az,
                "d": d.tolist(),
                "delta_site_deg": float(np.degrees(d_site)),
                "delta_cap_deg_min_max": [float(dq.min()), float(dq.max())],
                "delta_cap_deg_mean": float(np.sum(dq * WA) / WA.sum()),
                "spread": spread,
                "rotation_effect": rot_eff,
                "altitude_effect": alt,
                "direct_vs_VArot_boundary": total,
                "spread_over_rotation": (
                    spread["max"] / rot_eff["max"] if rot_eff["max"] > 0 else 0.0
                ),
                "spread_over_altitude": (
                    spread["max"] / alt["max"] if alt["max"] > 0 else 0.0
                ),
            }
        )
    return out


def cmd_rotation(a):
    t0, c0 = time.time(), time.process_time()
    f = Field(a.sky, a.h_ref, a.half_width, a.cap)
    rows = rotation_spread(f)
    res = {
        "setting": {
            "sky": a.sky,
            "h_ref_km": a.h_ref,
            "half_width_deg": a.half_width,
            "cap_deg": a.cap,
        },
        "tests": rows,
        "ks_sha256": f.ks_sha,
        "tables_sha256": f.hashes,
        "command": " ".join(sys.argv),
        "script_sha256": sha256(os.path.abspath(__file__)),
        "shift_cells_sha256": sha256(SC.__file__),
        "cpu_s": time.process_time() - c0,
        "wall_s": time.time() - t0,
    }
    keys = (
        ("spread", "single site delta against the delta of every cap point"),
        (
            "direct_vs_VArot_boundary",
            "direct construction against the boundary "
            "of V_A^rot (flat shift, site delta)",
        ),
        ("rotation_effect", "rotation effect itself (per-point delta against " "none)"),
        ("altitude_effect", "altitude effect itself (shift d against 0)"),
    )
    L = [
        "# G2.4(b): what the single delta of the site leaves out (no solve)",
        "",
        "`GATES.md`, addition of 2026-11-30 to the entry of G2.4(b) (the rotation of "
        "the local frame). Units: the no-cutoff boundary B0 of the bin and nucleon; "
        "orders 0-8, cosine and sine parts, per chain, bin and nucleon (the measure "
        "of `stencil`); sectors synthesised from the orders; rms over the entries; "
        "number = sum_k dD_k dE_k / sum_k B0_k dE_k per chain, sector, nucleon. "
        "Setting: " + json.dumps(res["setting"]) + ".",
        "",
        "Both sides at the exact displaced positions on the sphere (the direct "
        "construction of the flat-shift estimate); one side turns the frame of every "
        "cap point by its own delta, the other by the delta of the site "
        "(`shift_cells.frame_rotation_deg`, the delta of V_A^rot).",
        "",
        "| cos Z | delta at the site, max [deg] | delta over the cap, range [deg] | "
        "spread: orders / sectors / rms / number | spread / rotation effect | "
        "spread / altitude effect | direct vs V_A^rot boundary: orders |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in TEST_C:
        sub = [x for x in rows if x["cosz"] == c]
        L.append(
            f"| {c} | {max(abs(x['delta_site_deg']) for x in sub):.2f} | "
            f"{min(x['delta_cap_deg_min_max'][0] for x in sub):.2f} to "
            f"{max(x['delta_cap_deg_min_max'][1] for x in sub):.2f} | "
            f"{max(x['spread']['max'] for x in sub):.2e} / "
            f"{max(x['spread']['sector_max'] for x in sub):.2e} / "
            f"{max(x['spread']['rms'] for x in sub):.1e} / "
            f"{max(x['spread']['number_max'] for x in sub):.2e} | "
            f"{max(x['spread_over_rotation'] for x in sub):.3f} | "
            f"{max(x['spread_over_altitude'] for x in sub):.3f} | "
            f"{max(x['direct_vs_VArot_boundary']['max'] for x in sub):.2e} |"
        )
    k = max(range(len(rows)), key=lambda i: rows[i]["spread"]["max"])
    L += [
        "",
        "Largest over the 72 test directions (orders / sectors / rms / number):",
        "",
    ]
    for key, txt in keys:
        mx = {
            q: max(x[key][q] for x in rows)
            for q in ("max", "sector_max", "rms", "number_max")
        }
        L.append(
            f"- {txt}: {mx['max']:.3e} / {mx['sector_max']:.3e} / "
            f"{mx['rms']:.2e} / {mx['number_max']:.3e}"
        )
    L += [
        f"- spread / rotation effect, largest over the tests: "
        f"{max(x['spread_over_rotation'] for x in rows):.3f}; spread / altitude "
        f"effect: {max(x['spread_over_altitude'] for x in rows):.3f}",
        f"- largest spread at cos Z {rows[k]['cosz']}, azimuth {rows[k]['az']:.0f} "
        f"deg: {json.dumps(rows[k]['spread']['at'])}",
        "",
        f"Compute: {res['cpu_s'] / 60:.1f} core-min (process), "
        f"{res['wall_s'] / 60:.1f} min wall.",
        "",
        "Command: `" + res["command"] + "`",
        "",
        f"Script sha256: {res['script_sha256']}; shift_cells.py "
        f"{res['shift_cells_sha256']}; kernel set {f.ks_sha}.",
        "",
        f"Tables used ({len(f.hashes)}; sha256 in `rotation.json`).",
    ]
    write_pair(a.outdir or OUTDIR_ROT, a.name or "rotation", L, res)


def cmd_stencil(a):
    t0, c0 = time.time(), time.process_time()
    f = Field(a.sky, a.h_ref, a.half_width, a.cap)
    n_w = int(np.sum(np.any([f.W(s) > 0 for s in SC.SIX], axis=0)))
    first = first_check(f)
    cands = {}
    names = list(CANDIDATES) if a.candidates == "all" else a.candidates.split(";")
    for name in names:
        sh, sp, note = CANDIDATES[name]
        r = run_candidate(f, sh, sp)
        r["note"] = note
        cands[name] = r
        print(
            f"{name}: n {r['n']} unisolvent {r['unisolvent']} cond "
            f"{r['cond']:.3g} max {r.get('max', np.nan):.3e}",
            flush=True,
        )
    flat = flat_shift(f)
    res = {
        "limit": LIMIT,
        "setting": {
            "sky": a.sky,
            "h_ref_km": a.h_ref,
            "half_width_deg": a.half_width,
            "cap_deg": a.cap,
        },
        "tables_with_weight_in_six_caps": n_w,
        "first_check": first,
        "candidates": cands,
        "flat_shift": flat,
        "ks_sha256": f.ks_sha,
        "tables_sha256": f.hashes,
        "command": " ".join(sys.argv),
        "script_sha256": sha256(os.path.abspath(__file__)),
        "shift_cells_sha256": sha256(SC.__file__),
        "cpu_s": time.process_time() - c0,
        "wall_s": time.time() - t0,
    }
    six = cands.get("a: six (gate)")
    L = [
        "# G2.4(b) before the solves: first check, stencil check, flat shift",
        "",
        "`GATES.md`, entry of 2026-11-30, sections 2 and 3. No solve. Units: the "
        "no-cutoff boundary B0 of the bin and nucleon. M = 8. Setting: "
        + json.dumps(res["setting"])
        + ".",
        "",
        f"Tables at 15 km with a weight in one of the six shifted caps: {n_w} "
        "(of 91).",
        "",
    ]
    if six is not None:
        L += [
            f"## Stencil check (gated, limit {LIMIT}): "
            f"**{'PASS' if six['pass'] else 'FAIL'}** for the six shifts",
            "",
            f"Largest |interpolated - direct| / B0 over the 72 test displacements, "
            f"chains, bins, nucleons, orders 0-8 and parts: **{six['max']:.3e}** "
            f"at cos Z {six['worst_test']['cosz']}, azimuth "
            f"{six['worst_test']['az']:.0f} deg, {json.dumps(six['worst_test']['at'])}.",
            "",
        ]
    L += [
        "## Candidate stencils",
        "",
        "| stencil | n | space | cond | gated max | per sector | rms (max / mean "
        "over tests) | number | ratio to altitude effect | max per cos Z (0, 0.05, "
        "0.1, 0.15, 0.25, 0.5) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in cands.items():
        if not r["unisolvent"]:
            L.append(
                f"| {name} | {r['n']} | {r['space']} | not unisolvent | | | | | " "| |"
            )
            continue
        L.append(
            f"| {name} | {r['n']} | {r['space']} | {r['cond']:.3g} | "
            f"{r['max']:.2e} | {r['sector_max']:.2e} | {r['rms_max']:.1e} / "
            f"{r['rms_mean']:.1e} | {r['number_max']:.2e} | {r['ratio_max']:.3f} "
            "| " + ", ".join(f"{v:.1e}" for v in r["max_per_cosz"].values()) + " |"
        )
    L += ["", "Where the largest error sits (worst test of each stencil):", ""]
    for name, r in cands.items():
        if r["unisolvent"]:
            L.append(
                f"- {name}: {json.dumps(r['worst_test']['at'])}; per order "
                + ", ".join(f"{v:.1e}" for v in r["worst_test"]["per_order"])
                + f"; ground chains {r['ground_chains_max']:.2e}, tangent "
                f"chains {r['tangent_chains_max']:.2e}; on the smooth part "
                f"(cubic fit over the nodes) {r['smooth_part_max']:.2e}, on the "
                f"rough part {r['rough_part_max']:.2e}; worst test: sum |dW| "
                f"{r['worst_test_sum_abs_dW']:.2e}, share on the cap-edge nodes "
                f"{r['worst_test_edge_share_dW']:.2f}"
            )
    f0 = first[0]
    fm = max(first[1:], key=lambda x: x["max"])
    L += [
        "",
        "## First check (reported): cap deficit at 15 km against h_ref = 0, " "grid A",
        "",
        f"- shift 0: orders max {f0['max']:.3e} (at {json.dumps(f0['at'])}), "
        f"sectors max {f0['sector_max']:.3e}, rms {f0['rms']:.2e}, number "
        f"{f0['number_max']:.3e} (worst chain {f0['number_worst_chain']['desc']})",
        f"- with the shift of the test directions, largest: orders max "
        f"{fm['max']:.3e} at cos Z {fm['cosz']}, azimuth {fm['az']:.0f} "
        f"({json.dumps(fm['at'])}), sectors max {fm['sector_max']:.3e}, number "
        f"{fm['number_max']:.3e} (worst chain {fm['number_worst_chain']['desc']})",
        "- per cos Z (largest over the azimuths, orders / sectors / number): "
        + "; ".join(
            f"{c}: {max(x['max'] for x in first[1:] if x['cosz'] == c):.2e} / "
            f"{max(x['sector_max'] for x in first[1:] if x['cosz'] == c):.2e} / "
            f"{max(x['number_max'] for x in first[1:] if x['cosz'] == c):.2e}"
            for c in TEST_C
        ),
        "",
    ]
    L += [
        "## Flat shift against the displacement on the sphere (reported)",
        "",
        "| cos Z | largest position error [deg] | largest frame rotation [deg] | "
        "position only: orders max / sectors max / number | with rotation: "
        "orders max | altitude effect (orders max) |",
        "|---|---|---|---|---|---|",
    ]
    for c in TEST_C:
        sub = [x for x in flat if x["cosz"] == c]
        L.append(
            f"| {c} | {max(x['position_err_deg_max'] for x in sub):.3f} | "
            f"{max(x['rotation_deg_max'] for x in sub):.2f} | "
            f"{max(x['position_only']['max'] for x in sub):.2e} / "
            f"{max(x['position_only']['sector_max'] for x in sub):.2e} / "
            f"{max(x['position_only']['number_max'] for x in sub):.2e} | "
            f"{max(x['with_rotation']['max'] for x in sub):.2e} | "
            f"{max(x['altitude_effect_max'] for x in sub):.2e} |"
        )
    L += [
        "",
        f"Compute: {res['cpu_s'] / 60:.1f} core-min (process), "
        f"{res['wall_s'] / 60:.1f} min wall.",
        "",
        "Command: `" + res["command"] + "`",
        "",
        f"Script sha256: {res['script_sha256']}; shift_cells.py "
        f"{res['shift_cells_sha256']}; kernel set {f.ks_sha}.",
        "",
        f"Tables used ({len(f.hashes)}; sha256 in `stencil.json`).",
    ]
    write_pair(a.outdir, a.name, L, res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tables", "stencil", "rotation"))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--sky", default=SKY15, help="tests only: another directory")
    ap.add_argument("--h-ref", type=float, default=15.0, help="tests only")
    ap.add_argument("--half-width", type=float, default=15.0, help="tests only")
    ap.add_argument("--cap", type=float, default=CAP, help="tests only")
    ap.add_argument(
        "--candidates",
        default="all",
        help="'all' or names of CANDIDATES separated by ';'",
    )
    a = ap.parse_args(argv)
    if a.cmd != "rotation":
        a.outdir = a.outdir or OUTDIR
        a.name = a.name or "stencil"
    return {"tables": cmd_tables, "stencil": cmd_stencil, "rotation": cmd_rotation}[
        a.cmd
    ](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
