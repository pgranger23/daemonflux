"""Location solve of the mode path (cascade3d C2): tangents of the azimuthal orders.

Geometry, kernel set and settings: those of the frozen C1 solve
(``g2_7.build_geometry``);
guard: the setting of G2.7 (``solver3d.GUARD_PROTOTYPE``).  The boundary is the deficit
of one location's sky table (h_ref = 0) on the chains and the 36 sectors; the orders
are ``assemble3d.order_tangents``.

The boundary is one location (``--xy``) or the cap average over a grid
(``--cap 10 --spacing 5``; ``assemble3d.grid_deficit``).  G2.4(b) (entry of
2026-11-30): ``--sky-dir DIR --h-ref 15 --half-width 15 --shift dx,dy`` takes the
tables at h_ref = 15 km and the cap average shifted by (dx, dy) degrees (x east,
y north; ``LocationGrid.cap_weights``).  The defaults are the frozen behaviour (the
tables of the freeze, h_ref = 0, no shift, half-width 10).  The cost json records
the four in ``boundary``.

Steps::

    taskset -c CORES $PY run_solve3d.py run OUTDIR --xy 0,0 --M 12 \
        --orders 0c,1c,1s --batch 3 --tag A [--cache DIR]
    $PY run_solve3d.py combine OUTDIR --tags A,B,... --M 12 --out site_M12.npz

``run`` writes ``OUTDIR/tangents_<tag>.npz`` (ground tables of every tangent, the
primal, residuals, timing and cost) and refuses to overwrite.  ``combine`` writes the
cells: ``phi_cut`` (species, bands, rows, 12 azimuth bins) with all orders up to M,
``phi_cut_M<m>`` for the partial sums asked with ``--partial``, ``phi_0`` (species,
bands, rows) and the axes.
"""

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SKY_DIR = os.path.join(N3, "c2", "solver", "sky")
#: the setting of the boundary term when nothing is said: level 1 of the moments
#: (``boundary.EnergyMoments``).  G2.9 FAILED at level 0 on 2026-12-01 and level 1,
#: converged, became the setting (rule 4).  ``--e-moments 0`` is the frozen scheme.
DEFAULT_E_MOMENTS = 1


def cpu():
    t = os.times()
    return t.user + t.system


def parse_orders(text, M):
    if text == "all":
        return None
    out = []
    for it in text.split(","):
        out.append((int(it[:-1]), it[-1]))
    for m, _p in out:
        if m > M:
            raise SystemExit("order above M")
    return out


def parse_shift(text):
    """``"dx,dy"`` [deg] (x east, y north) -> ``(dx, dy)`` as floats."""
    v = tuple(float(t) for t in str(text).split(","))
    if len(v) != 2:
        raise SystemExit("--shift: two values dx,dy")
    return v


def run_boundary(a, ry, ks):
    """Boundary of ``run``: the deficit ``Dc`` (chain, sector, bin, x), the
    tables used ``[(index, weight, path)]`` and the ``boundary`` record of the
    cost json, from the options ``a`` (``spacing``, ``half_width``, ``shift``,
    ``cap``, ``xy``, ``sky_dir``, ``h_ref``)."""
    import assemble3d as A3
    import boundary as B

    e_sub = int(getattr(a, "e_sub", 1))
    e_mom = getattr(a, "e_moments", None)
    if e_mom is not None:
        if e_sub != 1:
            raise SystemExit("--e-moments and --e-sub exclude each other")
        if int(e_mom) not in (0, 1, 2):
            raise SystemExit("--e-moments: 0, 1 or 2")
    elif e_sub == 1:
        e_mom = DEFAULT_E_MOMENTS          # the setting when nothing is said
    grid = B.LocationGrid(B.parse_spacing(a.spacing), a.half_width)
    shift = parse_shift(a.shift)
    if a.cap > 0:
        weights = grid.cap_weights(a.cap, shift=shift)
        where = {"cap_deg": a.cap, "spacing_deg": list(grid.spacing_xy)}
    else:
        if shift != (0.0, 0.0):
            raise SystemExit("--shift needs a cap (--cap)")
        x, y = (float(v) for v in a.xy.split(","))
        weights = np.zeros(grid.n)
        weights[grid.node_index(x, y)] = 1.0
        where = {"xy": [x, y], "spacing_deg": list(grid.spacing_xy)}
    where.update({"shift_deg": list(shift), "h_ref_km": a.h_ref,
                  "half_width_deg": list(grid.half_width_xy),
                  "sky_dir": os.path.abspath(a.sky_dir)})
    gw = B.GroupWeights(ks.e_bins, model="GSFG:GH")
    nodes = B.line_nodes()
    cw = B.chain_weights(ry, nodes)
    if e_sub == 1 and not e_mom:
        # the frozen path: --e-moments 0, level 0, the scheme of the frozen state
        Dc, used = A3.grid_deficit(a.sky_dir, grid, weights, gw, ks, cw,
                                   h_ref_km=a.h_ref)
        where["e_moments"] = 0
    elif e_mom:
        Dc, used = energy_moments_deficit(a, grid, weights, ks, cw, int(e_mom))
        where["e_moments"] = int(e_mom)
    else:
        Dc, used = energy_level_deficit(a, grid, weights, ks, cw)
        where["e_sub"] = e_sub
    for _p, _w, tp in used:
        t = B.SkyTable.load(tp)
        if not all(np.array_equal(t.nodes[k], nodes[k]) for k in nodes):
            raise SystemExit(f"{tp}: line nodes differ from boundary.line_nodes()")
        if float(t.h_ref_km) != a.h_ref:
            raise SystemExit(f"{tp}: h_ref {float(t.h_ref_km)} != {a.h_ref}")
    return Dc, used, where


def energy_level(a, ks):
    """``boundary.EnergyLevels`` of ``--e-sub`` sub-bins per bin (G2.9, stage A)."""
    import assemble3d as A3
    import boundary as B

    n = int(a.e_sub)
    lev = int(round(np.log2(n)))
    if n < 1 or 2 ** lev != n:
        raise SystemExit("--e-sub: a power of 2")
    _idx, b0 = A3.b0_rows(ks)
    return B.EnergyLevels(ks.e_bins, ks.e_grid, np.asarray(b0, float), lev,
                          model="GSFG:GH")


def energy_level_deficit(a, grid, weights, ks, cw):
    """The cap deficit of ``run_boundary`` at the energy level of ``--e-sub``:
    sum_P W_P D_P with ``EnergyLevels.deficit_lines`` of each table, on the chains
    (``deficit_chains`` against the level's own no-cutoff boundary)."""
    import boundary as B

    EL = energy_level(a, ks)
    D, used = None, []
    for p, w in enumerate(weights):
        if w == 0.0:
            continue
        path = B.table_path(a.sky_dir, (grid.x[p], grid.y[p]), a.h_ref)
        t = B.SkyTable.load(path)
        grid.check_table(t, p)
        Dp = w * B.deficit_chains(EL.deficit_lines(t), cw, EL.b0)
        D = Dp if D is None else D + Dp
        used.append((p, float(w), path))
    return D, used


def chains_linear(D_lines, cw, b0):
    """``boundary.deficit_chains`` without its clip (a linear scheme: the moments
    may move a little deficit beyond a bin's own boundary); lines that never reach
    the injection sphere carry b0."""
    i0, i1, w0, w1, never = cw
    D = (w0[:, None, None, None] * D_lines[i0]
         + w1[:, None, None, None] * D_lines[i1])
    D[never] = np.asarray(b0, float).T[None]
    return D


def energy_moments_deficit(a, grid, weights, ks, cw, order=None):
    """The cap deficit of ``run_boundary`` at the level of ``--e-moments`` (G2.9 as
    fixed on 2026-12-01: ``boundary.EnergyMoments``): sum_P W_P D_P with
    ``EnergyMoments(order).deficit_lines`` of each table, on the chains without
    clipping.  The no-cutoff boundary is unchanged, so the primal is not touched."""
    import assemble3d as A3
    import boundary as B

    _idx, b0 = A3.b0_rows(ks)
    order = int(a.e_moments) if order is None else int(order)
    EM = B.EnergyMoments(ks.e_bins, ks.e_grid, np.asarray(b0, float), order,
                         model="GSFG:GH")
    D, used = None, []
    for p, w in enumerate(weights):
        if w == 0.0:
            continue
        path = B.table_path(a.sky_dir, (grid.x[p], grid.y[p]), a.h_ref)
        t = B.SkyTable.load(path)
        grid.check_table(t, p)
        Dp = w * chains_linear(EM.deficit_lines(t), cw, EM.b0)
        D = Dp if D is None else D + Dp
        used.append((p, float(w), path))
    return D, used


def cmd_run(a):
    import assemble3d as A3
    import boundary as B
    import g2_7
    import solver3d as S3

    if a.cache:
        S3.enable_compilation_cache(a.cache)
    path = os.path.join(a.outdir, f"tangents_{a.tag}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    w0, c0 = time.time(), cpu()
    ry, ks, sha = g2_7.build_geometry()
    Dc, used, where = run_boundary(a, ry, ks)
    allt = A3.order_tangents(Dc, a.M, ks)
    want = parse_orders(a.orders, a.M)
    tl = allt if want is None else [t for t in allt if (t[0], t[1]) in want]
    if want is not None and len(tl) != len(want):
        raise SystemExit("an asked order has no tangent")
    ts = S3.TangentSolver(ry, ks, guard=S3.GUARD_PROTOTYPE)
    top_c = None
    if a.e_sub != 1:
        # Phi_0 treated alike (G2.9): the primal of the level's own no-cutoff
        # boundary of p and n on every chain
        (ip, iN), _b0 = A3.b0_rows(ks)
        EL = energy_level(a, ks)
        top = np.array(ks.phi_top, float)
        top[ip], top[iN] = EL.b0[0], EL.b0[1]
        top_c = np.broadcast_to(top[:, :, None], top.shape + (ry.Nl,)).copy()
    w1, c1 = time.time(), cpu()
    r = A3.run_tangents(ts, tl, a.batch, log=lambda s: print(s, flush=True),
                        top_c=top_c)
    w2, c2 = time.time(), cpu()
    cost = {"setup_cpu_s": c1 - c0, "solve_cpu_s": c2 - c1, "total_cpu_s": c2 - c0,
            "total_wall_s": w2 - w0,
            "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024.0 ** 2, "affinity": sorted(os.sched_getaffinity(0)),
            "batch": a.batch, "n_tangents": len(tl), "timing": r["timing"],
            "boundary": where,
            "sky": [(p, w, tp, B._sha256(tp)) for p, w, tp in used],
            "ks_sha256": sha,
            "guard": S3.GUARD_PROTOTYPE.as_dict(), "M": a.M,
            "res_max": float(r["res"].max()),
            "d_res_max": float(r["d_res"].max()),
            "d_up_res": r["d_up_res"].tolist()}
    print(json.dumps({k: v for k, v in cost.items() if k != "timing"}, indent=1),
          flush=True)
    np.savez(path, mu0=r["mu0"], I=r["I"], F_ground=r["F_ground"], res=r["res"],
             up_res=r["up_res"], dI=r["dI"], dF_ground=r["dF_ground"],
             d_res=r["d_res"], d_up_res=r["d_up_res"],
             orders=np.array([t[0] for t in r["tangents"]]),
             parts=np.array([t[1] for t in r["tangents"]]),
             cost_json=json.dumps(cost), ground_mu0=ry.ground_mu0)


def load_tangents(outdir, tags):
    import kernelset as K

    import g2_7
    ks = K.KernelSet.load(g2_7.KS_PATH)
    tl, dI, dres, dF = [], [], [], []
    I0 = mu0 = None
    for t in tags:
        f = np.load(os.path.join(outdir, f"tangents_{t}.npz"))
        if I0 is None:
            I0, mu0, F0, res0 = f["I"], f["mu0"], f["F_ground"], f["res"]
        else:
            assert np.array_equal(f["I"], I0), "primal differs between runs"
        tl += [(int(m), str(p)) for m, p in zip(f["orders"], f["parts"])]
        dI.append(f["dI"])
        dres.append(f["d_res"])
        dF.append(f["dF_ground"])
    if len(set(tl)) != len(tl):
        raise SystemExit("an order is in two files")
    return {"ks": ks, "mu0": mu0, "I0": I0, "F0": F0, "res": res0, "tangents": tl,
            "dI": np.concatenate(dI), "d_res": np.concatenate(dres),
            "dF": np.concatenate(dF)}


def cmd_combine(a):
    import assemble as A
    import assemble3d as A3

    out = os.path.join(a.outdir, a.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    d = load_tangents(a.outdir, a.tags.split(","))
    need = {(m, p) for m in range(a.M + 1) for p in "cs" if not (p == "s" and m == 0)}
    if not need <= set(d["tangents"]):
        raise SystemExit(f"missing orders: {sorted(need - set(d['tangents']))}")
    ks = d["ks"]
    cells = {}
    for M in [a.M] + [int(v) for v in a.partial.split(",") if v]:
        Iaz = A3.azimuth_table(d["I0"], d["dI"], d["tangents"], M=M)
        cells[f"phi_cut_M{M}"] = A3.azimuth_cells(d["mu0"], Iaz, ks)
    np.savez(out, phi_cut=cells[f"phi_cut_M{a.M}"],
             phi_0=A3.phi0_cells(d["mu0"], d["I0"], ks),
             e_band_edges_GeV=np.asarray(A.G13_BAND_EDGES),
             cosz_edges=np.asarray(A.G13_COSZ_EDGES),
             azimuth_edges_deg=np.asarray(A3.AZ_EDGES),
             species=np.array(A.G13_SPECIES), tags=a.tags, **cells)
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "combine"))
    ap.add_argument("outdir")
    ap.add_argument("--xy", default="0,0")
    ap.add_argument("--cap", type=float, default=0.0,
                    help="cap radius [deg]: cap-average boundary (0: --xy)")
    ap.add_argument("--spacing", default="5",
                    help="one spacing or x,y [deg], e.g. 5,1.25")
    ap.add_argument("--sky-dir", default=SKY_DIR,
                    help="directory of the sky tables (default: the h_ref = 0 "
                    "tables of the freeze)")
    ap.add_argument("--h-ref", type=float, default=0.0,
                    help="reference altitude of the tables [km] (file names; the "
                    "stored h_ref_km is checked)")
    ap.add_argument("--shift", default="0,0",
                    help="dx,dy [deg]: flat shift of the cap points "
                    "(LocationGrid.cap_weights)")
    ap.add_argument("--half-width", type=float, default=10.0,
                    help="half-width of the location grid [deg] (15 for the "
                    "tables at h_ref = 15 km)")
    ap.add_argument("--e-sub", type=int, default=1,
                    help="G2.9 (stage A): sub-bins per energy bin of the boundary "
                    "term (boundary.EnergyLevels; Phi_0 alike: the primal takes the "
                    "level's no-cutoff boundary); 1: the frozen scheme")
    ap.add_argument("--e-moments", type=int, default=None,
                    help="G2.9 (fixed 2026-12-01): level 0, 1 or 2 of the moments "
                    "of the energy treatment (boundary.EnergyMoments); no option: "
                    "the setting DEFAULT_E_MOMENTS = 1 (since G2.9); 0: the frozen "
                    "path; excludes --e-sub")
    ap.add_argument("--M", type=int, default=12)
    ap.add_argument("--orders", default="all")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--tag", default="A")
    ap.add_argument("--tags", default="")
    ap.add_argument("--partial", default="6")
    ap.add_argument("--out", default="cells.npz")
    ap.add_argument("--cache", default="")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    return {"run": cmd_run, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
