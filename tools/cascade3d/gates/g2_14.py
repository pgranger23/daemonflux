"""G2.14, tangent chains by branch (stage B; reported, with a rule for the setting;
text ``stageA/GATES_STAGE_A_1m.md``; note ``stageB/G2.14_NOTE.md``).  No solve.

Subcommands (each writes new files only):

- ``tables``: do the members in the conventions "in" and "out" read only grid-A nodes
  that hold a table?  The table weights (``family.member_many(table_w=)``) of the
  selected members (default: training h >= 30 km and all held-out); writes
  ``OUT/G2.14_tables.json``.  A member reading a node without a table means G2.14
  needs a table that does not exist (rule of G2.11f: none is built).
- ``family OUT --conv in|out --part k --nparts N``: the family in that convention
  (as ``family_b.py family``).
- ``lattice OUT --conv in|out --part k --nparts N [--coarse-h]``: the lattice of step
  1 in that convention on the registered basis (setting as ``family_b.load_lattice``),
  optionally only at the 12 coarse-layer altitudes.
- ``evaluate --n N``: the cells with the tangent chains attached by branch (branch 0
  from the "in" lattice, branch 1 from the "out" lattice) against the tables'
  convention (``assemble_coef.iaz_parts(branches=)``), the same n modes; k, the rank
  at 0.003 in the measure of G2.11 that the union family (table, in, out) adds.  The
  rule: a cell above 0.5% makes the attachment by branch the setting; otherwise the
  convention stays and the extra modes are not solved.  One result file
  ``gates/G2.14/G2.14_n<NN>.*`` (never overwritten); ``--preview`` writes into
  ``stageB/preview_n<NN>/`` without a verdict.  The second reading "with the k modes"
  needs their solves and is not made here.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_14.py tables OUT --jobs 4
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

LIMIT = 5e-3
CONVS = ("in", "out")
_POOL = {}


def member_conv(m, conv, Fst, grid, nodes, table_w=None):
    import family as F
    import family_b as FB

    return F.member_many(*m, Fst, grid, nodes, radius_deg=FB.RADIUS,
                         n_quad=FB.NQUAD, tangent=conv, table_w=table_w)


def _check(arg):
    m, conv = arg
    g = _POOL["grid"]
    w = np.zeros(g.n)
    out = member_conv(m, conv, _POOL["Fst"], g, _POOL["nodes"], w)
    miss = [int(p) for p in np.flatnonzero((w != 0) & ~_POOL["have"])]
    return list(m), conv, bool(np.all(np.isfinite(out))), miss


def cmd_tables(a):
    import boundary as B
    import family_b as FB

    p = os.path.join(a.out, "G2.14_tables.json")
    if os.path.exists(p):
        raise SystemExit(f"{p} exists")
    grid = FB.grid_a()
    Fst, paths = FB.forb_stack(grid)
    have = np.zeros(grid.n, bool)
    have[list(paths)] = True
    tr, ho = FB.used_lists()
    sel = [m for m in tr if m[2] >= a.h_min] + list(ho)
    _POOL.update(Fst=Fst, grid=grid, nodes=B.line_nodes(), have=have)
    args = [(m, c) for m in sel for c in CONVS]
    if a.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(a.jobs) as pool:
            res = pool.map(_check, args, chunksize=4)
    else:
        res = [_check(x) for x in args]
    bad = [r for r in res if not r[2] or r[3]]
    nodes_missing = sorted({q for r in res for q in r[3]})
    rec = {"n_members": len(sel), "conventions": CONVS, "h_min_training": a.h_min,
           "tables_on_grid": int(have.sum()),
           "members_reading_a_node_without_table": len(bad),
           "examples": [r[:2] for r in bad[:10]],
           "nodes_without_table_read": [[float(grid.x[q]), float(grid.y[q])]
                                        for q in nodes_missing],
           "verdict": ("a table that does not exist is needed" if bad else
                       "every member reads only nodes with a table")}
    os.makedirs(a.out, exist_ok=True)
    with open(p, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("n_members", "tables_on_grid",
                                          "members_reading_a_node_without_table",
                                          "verdict")}))
    return 0 if not bad else 3


def cmd_family(a):
    import boundary as B
    import family_b as FB

    path = os.path.join(a.out, f"family_{a.conv}_part{a.part:02d}of{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    tr, ho = FB.used_lists()
    allm = [("t", i, m) for i, m in enumerate(tr)] + [("h", i, m)
                                                       for i, m in enumerate(ho)]
    mine = allm[a.part::a.nparts]
    grid = FB.grid_a()
    Fst, paths = FB.forb_stack(grid)
    nodes = B.line_nodes()
    F = []
    for _k, _i, m in mine:
        f = member_conv(m, a.conv, Fst, grid, nodes)
        if not np.all(np.isfinite(f)):
            raise SystemExit(f"member {m} ({a.conv}) reads a node without a table")
        F.append(f)
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, F=np.stack(F), kind=np.array([k for k, _i, _m in mine]),
             index=np.array([i for _k, i, _m in mine]), conv=np.asarray(a.conv),
             members=json.dumps([m for _k, _i, m in mine]), tables=json.dumps(paths))
    return 0


def cmd_lattice(a):
    import assemble_local as AL
    import boundary as B
    import family_b as FB
    import g2_7

    tag = "coarseh" if a.coarse_h else "step1"
    path = os.path.join(a.out, f"lattice_{a.conv}_{tag}_part{a.part:02d}of"
                        f"{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    _ry, ks, _s = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(FB.B3, "basis.npz"))
    basis = bz["basis"][:FB.N_FMODES]
    s, phi, h = FB.lattice_nodes(1)
    if a.coarse_h:
        h = np.array([x for x in h if np.any(np.abs(AL.layer_mids("coarse") - x)
                                             < 1e-9)])
    pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
           for i in range(s.size)]
    mine = pts[a.part::a.nparts]
    grid = FB.grid_a()
    Fst, _p = FB.forb_stack(grid)
    nodes = B.line_nodes()
    U = np.zeros((len(mine), basis.shape[0]))
    for q, (i, j, k) in enumerate(mine):
        al = s[i] * FB.alpha_of_c(0.0, h[k])
        c = FB.c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
        f = member_conv((c, float(phi[j]), float(h[k]), None, 0.0), a.conv, Fst,
                        grid, nodes)
        U[q] = basis @ FB.vec(f, W1, b0)
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, U=U, idx=np.array(mine), s=s, phi=phi, h=h,
             conv=np.asarray(a.conv))
    return 0


def load_conv_lattice(out, conv, tag="step1"):
    """(s, phi, h, U) of a convention, in the setting (as family_b.load_lattice)."""
    import glob

    import family_b as FB

    s = phi = h = U = None
    for p in sorted(glob.glob(os.path.join(out, f"lattice_{conv}_{tag}_part*.npz"))):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((s.size, phi.size, h.size, d["U"].shape[1]), np.nan)
        for (i, j, k), u in zip(d["idx"], d["U"]):
            U[i, j, k] = u
    if U is None or not np.all(np.isfinite(U)):
        raise SystemExit(f"lattice {conv} {tag} incomplete in {out}")
    bz = np.load(os.path.join(FB.B3, "basis.npz"))
    return s, phi, h, U + (bz["p_v0"] - bz["p_m00"])[:U.shape[-1]]


def union_k(out, b3=None):
    """k: rank at 0.003 (measure of G2.11, level 1) of the union family minus that
    of the tables' convention; the POD not centred, as G2.11."""
    import glob

    import family_b as FB
    import g2_11 as G11
    import g2_7

    _ry, ks, _s = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    Ftr, Fho, tr, ho, _t = FB.load_family(b3 or FB.B3)
    X = [np.stack([FB.vec(f, W1, b0) for f in Ftr])]
    Y = [np.stack([FB.vec(f, W1, b0) for f in Fho])]
    _s0, w0 = G11.curve(X[0], Y[0])
    for conv in CONVS:
        Ft = [None] * len(tr)
        Fh = [None] * len(ho)
        for p in sorted(glob.glob(os.path.join(out, f"family_{conv}_part*.npz"))):
            d = np.load(p)
            for f, k, i in zip(d["F"], d["kind"], d["index"]):
                (Ft if str(k) == "t" else Fh)[int(i)] = f
        if any(f is None for f in Ft + Fh):
            raise SystemExit(f"family {conv} incomplete in {out}")
        X.append(np.stack([FB.vec(f, W1, b0) for f in Ft]))
        Y.append(np.stack([FB.vec(f, W1, b0) for f in Fh]))
    _s1, w1 = G11.curve(np.concatenate(X), np.concatenate(Y))
    r0, r1 = G11.first(w0, 3e-3), G11.first(w1, 3e-3)
    return {"r_3e-3_table": r0, "r_3e-3_union": r1,
            "k": None if (r0 is None or r1 is None) else r1 - r0,
            "worst_entry_table": w0[:61], "worst_entry_union": w1[:61]}


def change_share(out, ns=(7, 26, 61), b3=None):
    """The share of the change between the conventions (member in "in" or "out"
    minus the member in the tables' convention, registered measure at level 1) that
    the first n registered vectors hold: |P_n Δ|^2 / |Δ|^2 pooled over all members
    (training and held out), per convention and both together (decision 6 of
    ``_1x``)."""
    import glob

    import family_b as FB
    import g2_7

    _ry, ks, _s = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    Ftr, Fho, tr, ho, _t = FB.load_family(b3 or FB.B3)
    F0 = list(Ftr) + list(Fho)
    basis = np.load(os.path.join(b3 or FB.B3, "basis.npz"))["basis"]
    res, tot = {}, {n: [0.0, 0.0] for n in ns}
    for conv in CONVS:
        Fc = {}
        for p in sorted(glob.glob(os.path.join(out, f"family_{conv}_part*.npz"))):
            d = np.load(p)
            for f, k, i in zip(d["F"], d["kind"], d["index"]):
                Fc[(str(k), int(i))] = f
        keys = [("t", i) for i in range(len(tr))] + [("h", i) for i in range(len(ho))]
        if any(k not in Fc for k in keys):
            raise SystemExit(f"family {conv} incomplete in {out}")
        D = np.stack([FB.vec(Fc[k], W1, b0) - FB.vec(f0, W1, b0)
                      for k, f0 in zip(keys, F0)])
        n2 = float((D ** 2).sum())
        C = D @ basis[:max(ns)].T
        res[conv] = {"rms_change_per_entry": float(np.sqrt(n2 / D.size))}
        for n in ns:
            p2 = float((C[:, :n] ** 2).sum())
            res[conv][f"share_first_{n}"] = p2 / n2 if n2 > 0 else None
            tot[n][0] += p2
            tot[n][1] += n2
    res["both"] = {f"share_first_{n}": (v[0] / v[1] if v[1] > 0 else None)
                   for n, v in tot.items()}
    return res


def cmd_evaluate(a):
    import assemble_coef as AC
    import assemble_local as AL
    import b_common as BC
    import b_preview as P

    md, js = P.out_paths("G2.14", a.n, a.preview, a.outdir)
    text = P.gate_text("**G2.14 Tangent chains by branch", "**Control of the layered")
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    hl = list(AL.layer_mids("coarse"))
    tag = "coarseh" if a.coarse_h else "step1"
    li, lo = (load_conv_lattice(a.lat_dir, c, tag) for c in CONVS)
    import lattice_interp as LI

    mvr = {}
    for rd in ("catmull_rom", "bilinear"):
        ref = AC.cells(I0, mu0, sv, ks, a.n, ucoef=LI.coef(lat, hl, rd))
        br = AC.cells(I0, mu0, sv, ks, a.n, branches=(LI.coef(li, hl, rd),
                                                      LI.coef(lo, hl, rd)))
        mvr[rd] = P.move(br, ref)
    mv = mvr["catmull_rom"]                 # the scheme's reading (decision 1)
    share = change_share(a.lat_dir)
    k = union_k(a.lat_dir) if a.with_k else None
    big = bool(mv["max"] > LIMIT)
    res = {"gate": "G2.14", "n": a.n, "preview": a.preview, "limit": LIMIT,
           "lattice_reading": "catmull_rom",
           "by_branch_vs_convention": mv,
           "by_branch_vs_convention_bilinear": mvr["bilinear"],
           "change_share_registered_vectors": share, "union": k,
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    if not a.preview:
        res["reading"] = ("a cell moves by more than 0.5%: the attachment by branch "
                          "becomes the setting (rule 4) and its modes stay" if big
                          else "no cell moves by more than 0.5%: the convention "
                          "stays and the extra modes are not solved (stop point 5)")
    L = P.header("G2.14: tangent chains by branch", os.path.abspath(__file__),
                 a.preview, a.n, text)
    if not a.preview:
        L += [f"## Reading: {res['reading']}", ""]
    L += ["The lattices are read in the scheme's setting (Catmull-Rom cubic in "
          "(s, phi), decision 1 of _1x); the bilinear reading is given beside.", "",
          f"By branch against the tables' convention, the same {a.n} modes: "
          f"{P.fmt(mv, LIMIT)}; cells above 0.5%: {mv['n_above_5e-3']} (bilinear "
          f"reading {mvr['bilinear']['max']:.3e}).", "",
          "The share of the change between the conventions (members in 'in' or "
          "'out' minus the tables' convention, all 1137 members, registered "
          "measure) held by the first registered vectors (decision 6):", ""]
    for cv, r in share.items():
        L.append(f"- {cv}: " + ", ".join(
            f"{k2.replace('share_first_', 'first ')}: {v:.3f}"
            if isinstance(v, float) and k2.startswith("share") else
            f"rms per entry {v:.2e}" for k2, v in r.items()))
    L.append("")
    if k is not None:
        L += [f"Union family: r at 0.003 {k['r_3e-3_union']} against "
              f"{k['r_3e-3_table']} (k = {k['k']}).", ""]
    L += ["The reading with the k modes needs their solves (not made here).", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


def main(argv=None):
    import b_common as BC

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tables", "family", "lattice", "evaluate"))
    ap.add_argument("out", nargs="?")
    ap.add_argument("--conv", choices=CONVS)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--coarse-h", action="store_true")
    ap.add_argument("--h-min", type=float, default=30.0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n", type=int)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--with-k", action="store_true")
    ap.add_argument("--lat-dir", default=os.path.join(BC.S, "stageB", "b7"))
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args(argv)
    if a.cmd in ("tables", "family", "lattice") and not a.out:
        raise SystemExit("OUT is required")
    if a.cmd in ("family", "lattice") and not a.conv:
        raise SystemExit("--conv in|out is required")
    return {"tables": cmd_tables, "family": cmd_family, "lattice": cmd_lattice,
            "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
