"""G2.9 before the solves: the levels of the energy treatment (reported, no cap solve).

``$N3/c2/solver/stageA/GATES_STAGE_A.md``, G2.9: "Before the solves, the levels in
the straight-ahead limit (the path of G2.2) on the 21 directions of G2.2: reported,
minutes."  Levels: ``boundary.EnergyLevels`` (level 0 = ``GroupWeights``, the
present scheme; level n: 2**n sub-bins per bin with their own cut shares, kernels
interpolated linearly in ln T between the bin nodes).

Subcommands (each writes ``NAME.md`` / ``.json`` / ``.npz`` in OUTDIR, never
overwriting):

``sa``: the straight-ahead path of G2.2 (``g2_2.solver_setup``: the six G1.1 lines,
the MCEq kernel set ``from_mceq("PHYS", loss=True)``, ``ModeSolver`` with
``GUARD_NONE``; the site's sky table, the ground line node of the cos Z and the
sector of the azimuth, as G2.2).  Boundary of level n: ``EnergyLevels`` with the
group weights of H3a (as G2.2) over the whole grid of the kernel set (as G2.2's
MCEq side, which has no lower limit); per chain the top ``b0_n - D_n`` (cut) and
``b0_n`` (no cut, Phi_0 treated alike).  K_n = Phi_cut,n / Phi_0,n for the four
neutrino species at the MCEq energies 0.1 to 100 GeV.  Reported: level n + 1
against level n, per direction and energy: |dK|, the signed dK and its mean per
decade of energy, the relative moves of Phi_cut and Phi_0; also K_n against the
not-alike K (Phi_0 of level 0).  MCEq is not run.

``boundary``: the deficit of the C2 cap (``cap10_B``: cap of 10 deg, grid B, h_ref 0,
GSFG:GH on the C2 kernel set) at levels 0..N: per chain, sector, bin and nucleon the
move of level n + 1 against n in units of B0 (largest), and the move of the
no-cutoff boundary b0_n.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_9_levels.py sa --levels 4
    taskset -c 4-7 $PY tools/cascade3d/gates/g2_9_levels.py boundary --levels 4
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
OUTDIR = os.path.join(N3, "c2", "solver", "stageA", "g2_9_levels")
NU = ("numu", "antinumu", "nue", "antinue")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cpu():
    t = os.times()
    return t.user + t.system


def outputs(outdir, name):
    os.makedirs(outdir, exist_ok=True)
    paths = [os.path.join(outdir, name + s) for s in (".md", ".json", ".npz")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    return paths


def solve_tops(sv, ks, r, tops):
    """One straight-ahead solve; ``tops[j] = (top_p (nE,), top_n (nE,))``."""
    import assemble as A

    names = list(ks.species)
    ip, iN = names.index("p+"), names.index("n0")
    top = np.broadcast_to(ks.phi_top[:, :, None], ks.phi_top.shape + (r.Nl,)).copy()
    for j, (tp, tn) in enumerate(tops):
        top[ip, :, j] = tp
        top[iN, :, j] = tn
    prm = ks.params()
    prm["phi_top_c"] = top
    out = sv.solve(prm)
    return A.ground_fluxes(sv, out)


def cmd_sa(a):
    import boundary as B
    import g2_2
    import solver3d as S3

    md, js, nz = outputs(a.outdir, a.name)
    c0, w0 = cpu(), time.time()
    tab = B.SkyTable.load(g2_2.SITE_TABLE)
    ns = int(tab.n_sectors)
    r, ks = g2_2.solver_setup(g2_2.COSZ)
    sv = S3.ModeSolver(r, ks, guard=S3.GUARD_NONE)
    names = list(ks.species)
    ip, iN = names.index("p+"), names.index("n0")
    others = [i for i in range(ks.nS) if i not in (ip, iN)]
    if np.any(ks.phi_top[others] != 0):
        raise SystemExit("primary boundary on species other than p, n")
    b0 = ks.phi_top[[ip, iN]]
    E = ks.e_grid
    sel = np.flatnonzero((E >= 0.1 - 1e-9) & (E <= 100.0 + 1e-6))
    cz_chain = g2_2.chain_cosz(r)
    rng = (float(ks.e_bins[0]), float(ks.e_bins[-1]))
    levels = list(range(a.levels + 1))
    ELs = [B.EnergyLevels(ks.e_bins, ks.e_grid, b0, n, model="H3A", e_range=rng)
           for n in levels]
    c1 = cpu()
    dirs = [(1.0, 0.0)] + [(c, az) for c in g2_2.COSZ[1:] for az in g2_2.AZIMUTHS]
    Kc = np.zeros((len(levels), len(dirs), len(NU), sel.size))
    Fc = np.zeros_like(Kc)
    F0 = np.zeros((len(levels), len(cz_chain), len(NU), sel.size))
    for li, EL in enumerate(ELs):
        g0 = solve_tops(sv, ks, r, [(EL.b0[0], EL.b0[1])] * r.Nl)
        for jl, c in enumerate(cz_chain):
            j = int(np.flatnonzero(np.isclose(g0["mu0"], c))[0])
            for q, sp in enumerate(NU):
                F0[li, jl, q] = g0[sp][j][sel]
        for az in g2_2.AZIMUTHS:
            sec = g2_2.sector_of(az, ns)
            tops = []
            for c in cz_chain:
                node = g2_2.node_of_cosz(tab, float(np.round(c, 10)))
                D = EL.deficit(np.asarray(tab.allowed[node, sec], float))   # (nE, 2)
                tops.append((EL.b0[0] - D[:, 0], EL.b0[1] - D[:, 1]))
            gf = solve_tops(sv, ks, r, tops)
            for jl, c in enumerate(cz_chain):
                cr = float(np.round(c, 10))
                if (cr, az) not in dirs:
                    continue
                d = dirs.index((cr, az))
                j = int(np.flatnonzero(np.isclose(gf["mu0"], c))[0])
                for q, sp in enumerate(NU):
                    Fc[li, d, q] = gf[sp][j][sel]
                    Kc[li, d, q] = Fc[li, d, q] / F0[li, jl, q]
        print(f"level {li} done, {(cpu() - c1) / 60:.1f} core-min", flush=True)
    chain_of = [int(np.flatnonzero(np.isclose(np.round(cz_chain, 10), c))[0])
                for c, _az in dirs]
    Ee = E[sel]
    dec = [(0.1, 1.0), (1.0, 10.0), (10.0, 100.0 + 1e-6)]
    rows = []
    for li in levels[:-1]:
        dK = Kc[li + 1] - Kc[li]
        dF0 = F0[li + 1] / F0[li] - 1
        dFc = Fc[li + 1] / Fc[li] - 1
        i = np.unravel_index(np.argmax(np.abs(dK)), dK.shape)
        per_dir = np.abs(dK).max(axis=(1, 2))
        rows.append({
            "pair": f"{li + 1}-{li}", "max_abs_dK": float(np.abs(dK[i])),
            "at": {"cosz": dirs[i[0]][0], "az": dirs[i[0]][1], "species": NU[i[1]],
                   "E_GeV": float(Ee[i[2]]), "K": float(Kc[li, i[0], i[1], i[2]])},
            "mean_signed_dK": float(dK.mean()),
            "mean_signed_dK_per_decade": [float(dK[..., (Ee >= lo) & (Ee < hi)].mean())
                                          for lo, hi in dec],
            "max_abs_dK_per_decade": [
                float(np.abs(dK[..., (Ee >= lo) & (Ee < hi)]).max()) for lo, hi in dec],
            "max_abs_dK_per_direction": per_dir.tolist(),
            "max_rel_dPhi0": float(np.abs(dF0).max()),
            "max_rel_dPhi0_per_decade": [float(np.abs(dF0[..., (Ee >= lo) & (Ee < hi)]
                                                      ).max()) for lo, hi in dec],
            "max_rel_dPhicut": float(np.abs(dFc).max()),
            "dK_over_half_percent_Phicut": float(
                np.max(np.abs(dK) * F0[li][chain_of] / Fc[li]) / 0.005)})
    # K with Phi_0 not alike (Phi_0 of level 0) against K alike
    notalike = []
    for li in levels[1:]:
        Kn = Fc[li] / F0[0][chain_of]
        notalike.append({"level": li, "max_abs_K_alike_minus_not": float(
            np.abs(Kc[li] - Kn).max())})
    ratios = [rows[i]["max_abs_dK"] / rows[i + 1]["max_abs_dK"]
              for i in range(len(rows) - 1) if rows[i + 1]["max_abs_dK"] > 0]
    cost = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0,
            "affinity": sorted(os.sched_getaffinity(0))}
    res = {"levels": levels, "dirs": dirs, "species": NU, "E_GeV": Ee.tolist(),
           "pairs": rows, "not_alike": notalike, "ratio_successive_max": ratios,
           "b0_moves": [float(np.max(np.abs(EL.b0 / np.where(b0 > 0, b0, 1) - 1)
                                     * (b0 > 0))) for EL in ELs],
           "sky_table": g2_2.SITE_TABLE, "sky_sha256": sha256(g2_2.SITE_TABLE),
           "cost": cost, "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "boundary_sha256": sha256(os.path.join(_HERE, "..", "boundary.py"))}
    np.savez(nz, K=Kc, Phi_cut=Fc, Phi_0=F0, E_GeV=Ee, dirs=np.array(dirs),
             species=np.array(NU), cz_chain=cz_chain)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# G2.9 levels in the straight-ahead limit (path of G2.2; reported)", "",
         f"21 directions, four neutrino species, MCEq energies 0.1 to 100 GeV; levels "
         f"{levels}; Phi_0 treated alike (its own level); cost "
         f"{cost['cpu_s'] / 60:.1f} core-min.", "",
         "| pair | max abs dK | at (cos Z, az, species, E, K) | mean signed dK | "
         "mean signed dK per decade 0.1-1, 1-10, 10-100 | max abs dK per decade | "
         "max rel dPhi_0 | max rel dPhi_cut | max dK / (0.5% Phi_cut/Phi_0) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for rr in rows:
        at = rr["at"]
        L.append(f"| {rr['pair']} | {rr['max_abs_dK']:.2e} | {at['cosz']:g}, "
                 f"{at['az']:g}, {at['species']}, {at['E_GeV']:.3g}, {at['K']:.3f} | "
                 f"{rr['mean_signed_dK']:+.2e} | " + ", ".join(
                     f"{v:+.1e}" for v in rr["mean_signed_dK_per_decade"]) + " | "
                 + ", ".join(f"{v:.1e}" for v in rr["max_abs_dK_per_decade"]) +
                 f" | {rr['max_rel_dPhi0']:.2e} | {rr['max_rel_dPhicut']:.2e} | "
                 f"{rr['dK_over_half_percent_Phicut']:.2f} |")
    L += ["", "Largest |dK| per direction (rows: pairs; columns: the 21 directions "
          "in the order (1,0), then cos Z 0.75 ... 0.05 x az 0, 90, 180, 270):", ""]
    for rr in rows:
        L.append(f"- {rr['pair']}: " + " ".join(f"{v:.1e}" for v in
                                               rr["max_abs_dK_per_direction"]))
    L += ["", "Ratio of successive largest moves: " + ", ".join(
        f"{v:.2f}" for v in ratios), "",
        "K alike against K with Phi_0 of level 0: " + ", ".join(
            f"level {d['level']}: {d['max_abs_K_alike_minus_not']:.2e}"
            for d in notalike), "",
        "Largest relative move of the no-cutoff boundary b0_n against b0 (bins with "
        "b0 > 0): " + ", ".join(f"{v:.2e}" for v in res["b0_moves"]), "",
        "Command:", "", f"    {res['command']}", "",
        f"Script sha256 {res['script_sha256']}; boundary.py {res['boundary_sha256']}"]
    with open(md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def cmd_boundary(a):
    import assemble3d as A3
    import boundary as B
    import g2_7

    md, js, nz = outputs(a.outdir, a.name)
    c0, w0 = cpu(), time.time()
    ry, ks, sha = g2_7.build_geometry()
    _idx, b0 = A3.b0_rows(ks)
    b0 = np.asarray(b0, float)
    grid = B.LocationGrid((5.0, 1.25), 10.0)
    W = grid.cap_weights(10.0)
    sky = os.path.join(N3, "c2", "solver", "sky")
    al = None
    nev = None
    for p in np.flatnonzero(W):
        t = B.SkyTable.load(B.table_path(sky, (grid.x[p], grid.y[p]), 0.0))
        grid.check_table(t, p)
        x = W[p] * np.asarray(t.allowed, float)
        al = x if al is None else al + x
        nev = np.asarray(t.never, bool) if nev is None else nev
    cw = B.chain_weights(ry, B.line_nodes())
    levels = list(range(a.levels + 1))
    Ds, b0s = [], []
    ok = b0.T > 0
    gw0 = B.GroupWeights(ks.e_bins, model="GSFG:GH")
    Dref = B.deficit_chains(
        np.clip(np.einsum("ijr,xkr->ijkx", 1.0 - al, gw0.C), 0, 1) * b0.T[None, None],
        cw, b0)
    for n in levels:
        EL = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, n, model="GSFG:GH")
        Dl = EL.deficit(al)
        Dl[nev] = EL.b0.T[None]
        Ds.append(B.deficit_chains(Dl, cw, EL.b0))
        b0s.append(EL.b0)
    dE = np.diff(ks.e_bins)
    rows = []
    for n in levels[:-1]:
        d = Ds[n + 1] - Ds[n]
        rr = np.where(ok, np.abs(d) / np.where(ok, b0.T, 1.0), 0.0)
        num = (d * dE[None, None, :, None]).sum(2) / (b0.T * dE[:, None]).sum(0)
        db = np.where(b0 > 0, np.abs(b0s[n + 1] - b0s[n]) / np.where(b0 > 0, b0, 1),
                      0.0)
        rows.append({"pair": f"{n + 1}-{n}", "max_entry_over_B0": float(rr.max()),
                     "max_number": float(np.abs(num).max()),
                     "mean_signed_number": float(num.mean()),
                     "max_b0_move": float(db.max()),
                     "b0_in_empty_bins": float(np.abs(b0s[n + 1][b0 == 0]).max()
                                               if np.any(b0 == 0) else 0.0)})
    lvl0_vs_frozen = float(np.abs(Ds[0] - Dref).max() / b0.max())
    cost = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0}
    res = {"pairs": rows, "level0_vs_GroupWeights_deficit": lvl0_vs_frozen,
           "cost": cost, "ks_sha256": sha, "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__))}
    np.savez(nz, b0_levels=np.array(b0s), b0=b0, e_bins=ks.e_bins)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# G2.9 levels at the boundary of cap10_B (reported)", "",
         f"Level 0 against the GroupWeights deficit: {lvl0_vs_frozen:.1e} of max B0.",
         "", "| pair | max entry / B0 | max number | mean signed number | max b0 move |"
         " b0 put into bins without flux (abs) |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['pair']} | {r['max_entry_over_B0']:.2e} | "
                 f"{r['max_number']:.2e} | {r['mean_signed_number']:+.2e} | "
                 f"{r['max_b0_move']:.2e} | {r['b0_in_empty_bins']:.2e} |")
    L += ["", f"Cost {cost['cpu_s'] / 60:.1f} core-min.", "", "Command:", "",
          f"    {res['command']}"]
    with open(md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sa", "boundary"))
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--name", default="")
    a = ap.parse_args(argv)
    a.name = a.name or {"sa": "straight_ahead", "boundary": "cap_boundary"}[a.cmd]
    return {"sa": cmd_sa, "boundary": cmd_boundary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
