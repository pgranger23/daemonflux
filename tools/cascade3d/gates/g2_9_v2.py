"""T4 of phase 1b (G2.9, reported): decomposition of the first halving, the moment
sequence straight ahead, and the error of the ln-T interpolation of the kernels.

``$N3/c2/solver/stageA/PHASE_1B_PLAN.md``, T4 (ii), (iv), (v).  The path of G2.2 as
``g2_9_levels.py sa`` (whose output ``straight_ahead.npz`` gives levels 0 and 1 of
the first sequence and Phi_0 of each); schemes:

- ``a``: ``EnergyLevels(level=1, bin_shares=True)``: 2 sub-bins, the content moved by
  the interpolation, the cut shares of the whole bin (level 0) kept;
- ``m1``, ``m2``: ``EnergyMoments(order=1, 2)`` (Phi_0 unchanged: b0 checked equal to
  the level-0 b0 to rounding, Phi_0 of level 0 reused).

(v) from ``stageA/yields/sa_yields.npz``: every bin's band-integrated yield against
the mean of its two neighbours (linear interpolation in ln T at the node).

Usage::

    taskset -c 4-7 /usr/bin/time -v -o T $PY gates/g2_9_v2.py OUTDIR
"""

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SA = os.path.join(N3, "c2", "solver", "stageA", "g2_9_levels", "straight_ahead.npz")
YI = os.path.join(N3, "c2", "solver", "stageA", "yields", "sa_yields.npz")
NU = ("numu", "antinumu", "nue", "antinue")


def cpu():
    t = os.times()
    return t.user + t.system


def stats(dK, E):
    dec = [(0.1, 1.0), (1.0, 10.0), (10.0, 100.0 + 1e-6)]
    return {"max_abs_dK": float(np.abs(dK).max()), "mean_signed_dK": float(dK.mean()),
            "mean_signed_per_decade": [float(dK[..., (E >= a) & (E < b)].mean())
                                       for a, b in dec],
            "max_abs_per_decade": [float(np.abs(dK[..., (E >= a) & (E < b)]).max())
                                   for a, b in dec]}


def interp_error():
    import assemble as A

    f = np.load(YI)
    Y, E, eb = f["Y"], f["E"], f["e_bins"]              # (7, 4, nE, 16, 2)
    dE = np.diff(eb)
    be = np.asarray(A.G13_BAND_EDGES)
    sp = [str(s) for s in f["species"]]
    out = {"species": sp, "cosz": f["cosz"].tolist(), "bins": f["bins"].tolist()}
    rel1, rel2 = [], []
    for b in range(len(be) - 1):
        sel = (E >= be[b]) & (E < be[b + 1])
        Yb = np.einsum("e,jsekx->jskx", dE[sel], Y[:, :, sel])   # (7, 4, 16, 2)
        mid = 0.5 * (Yb[:, :, :-2] + Yb[:, :, 2:])
        own = Yb[:, :, 1:-1]
        ok = own > 0
        r1 = np.where(ok, mid / np.where(ok, own, 1) - 1, np.nan)   # (7,4,14,2)
        sec = Yb[:, :, :-2] - 2 * own + Yb[:, :, 2:]
        fst = 0.5 * (Yb[:, :, 2:] - Yb[:, :, :-2])
        r2 = np.where(np.abs(fst) > 0, sec / np.where(np.abs(fst) > 0, fst, 1), np.nan)
        rel1.append(r1)
        rel2.append(r2)
    rel1, rel2 = np.array(rel1), np.array(rel2)          # (10, 7, 4, 14, 2)
    out["per_species_band"] = {
        sp[s]: {"max_abs": np.nanmax(np.abs(rel1[:, :, s]), axis=(1, 2, 3)).tolist(),
                "mean": np.nanmean(rel1[:, :, s], axis=(1, 2, 3)).tolist()}
        for s in range(4)}
    out["overall"] = {"max_abs": float(np.nanmax(np.abs(rel1))),
                      "mean": float(np.nanmean(rel1)),
                      "share_positive": float(np.nanmean(rel1 > 0))}
    out["per_bin_mean"] = np.nanmean(rel1, axis=(0, 1, 2, 4)).tolist()
    out["second_over_first_diff_median_abs"] = float(np.nanmedian(np.abs(rel2)))
    return out


def main(argv=None):
    import boundary as B
    import g2_2
    import g2_9_levels as GL
    import solver3d as S3

    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    os.makedirs(out, exist_ok=True)
    md, js = (os.path.join(out, "g2_9_v2_sa" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
    c0, w0 = cpu(), time.time()
    old = np.load(SA)
    tab = B.SkyTable.load(g2_2.SITE_TABLE)
    ns = int(tab.n_sectors)
    r, ks = g2_2.solver_setup(g2_2.COSZ)
    sv = S3.ModeSolver(r, ks, guard=S3.GUARD_NONE)
    names = list(ks.species)
    b0 = ks.phi_top[[names.index("p+"), names.index("n0")]]
    E = ks.e_grid
    sel = np.flatnonzero((E >= 0.1 - 1e-9) & (E <= 100.0 + 1e-6))
    if not np.allclose(old["E_GeV"], E[sel]):
        raise SystemExit("energies differ from the phase-1 file")
    rng = (float(ks.e_bins[0]), float(ks.e_bins[-1]))
    cz_chain = g2_2.chain_cosz(r)
    dirs = [tuple(d) for d in old["dirs"]]
    chain_of = [int(np.flatnonzero(np.isclose(np.round(cz_chain, 10), c))[0])
                for c, _az in dirs]
    sch = {"a": B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 1, model="H3A",
                               e_range=rng, bin_shares=True),
           "m1": B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 1, model="H3A",
                                 e_range=rng),
           "m2": B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 2, model="H3A",
                                 e_range=rng)}
    L1 = B.EnergyLevels(ks.e_bins, ks.e_grid, b0, 1, model="H3A", e_range=rng)
    checks = {"a_b0_vs_level1": float(np.max(np.abs(sch["a"].b0 - L1.b0))
                                      / b0.max()),
              "m1_b0_vs_b0": float(np.max(np.abs(sch["m1"].b0 - b0)) / b0.max()),
              "m2_b0_vs_b0": float(np.max(np.abs(sch["m2"].b0 - b0)) / b0.max())}
    F0 = {"a": old["Phi_0"][1], "m1": old["Phi_0"][0], "m2": old["Phi_0"][0]}
    K = {"L0": old["K"][0], "L1": old["K"][1]}
    for name, EL in sch.items():
        Kc = np.zeros_like(old["K"][0])
        for az in g2_2.AZIMUTHS:
            sec = g2_2.sector_of(az, ns)
            tops = []
            for c in cz_chain:
                node = g2_2.node_of_cosz(tab, float(np.round(c, 10)))
                D = EL.deficit(np.asarray(tab.allowed[node, sec], float))
                tops.append((EL.b0[0] - D[:, 0], EL.b0[1] - D[:, 1]))
            gf = GL.solve_tops(sv, ks, r, tops)
            for jl, c in enumerate(cz_chain):
                cr = float(np.round(c, 10))
                if (cr, az) not in dirs:
                    continue
                d = dirs.index((cr, az))
                j = int(np.flatnonzero(np.isclose(gf["mu0"], c))[0])
                for q, sp in enumerate(NU):
                    Kc[d, q] = gf[sp][j][sel] / F0[name][chain_of[d], q]
        K[name] = Kc
        print(name, "done", (cpu() - c0) / 60, flush=True)
    Ee = E[sel]
    F0r = old["Phi_0"]
    res = {"checks": checks,
           "ii_a_interp_on": stats(K["a"] - K["L0"], Ee),
           "ii_b_shares_refined": stats(K["L1"] - K["a"], Ee),
           "ii_full_first_halving": stats(K["L1"] - K["L0"], Ee),
           "ii_phi0_move_a": float(np.abs(F0r[1] / F0r[0] - 1).max()),
           "iv_m1_vs_0": stats(K["m1"] - K["L0"], Ee),
           "iv_m2_vs_m1": stats(K["m2"] - K["m1"], Ee),
           "iv_phi0_move": max(checks["m1_b0_vs_b0"], checks["m2_b0_vs_b0"]),
           "v_interp_error": interp_error()}
    res["cost"] = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0}
    res["command"] = " ".join(sys.argv)
    np.savez(os.path.join(out, "g2_9_v2_sa.npz"), **{f"K_{k}": v for k, v in K.items()})
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# T4: G2.9 straight ahead, decomposition and moment sequence", "",
         "| step | max abs dK | mean signed dK | mean signed per decade 0.1-1, 1-10, "
         "10-100 | max abs per decade |", "|---|---|---|---|---|"]
    for k, lab in (("ii_a_interp_on", "(ii a) interpolation on, level-0 shares"),
                   ("ii_b_shares_refined", "(ii b) shares refined, interpolation on"),
                   ("ii_full_first_halving", "first halving (phase 1)"),
                   ("iv_m1_vs_0", "(iv) moments order 1 vs 0"),
                   ("iv_m2_vs_m1", "(iv) moments order 2 vs 1")):
        s = res[k]
        L.append(f"| {lab} | {s['max_abs_dK']:.2e} | {s['mean_signed_dK']:+.2e} | "
                 + ", ".join(f"{v:+.1e}" for v in s["mean_signed_per_decade"]) + " | "
                 + ", ".join(f"{v:.1e}" for v in s["max_abs_per_decade"]) + " |")
    v = res["v_interp_error"]
    L += ["", f"Phi_0 move: (ii a) {res['ii_phi0_move_a']:.2%}, (ii b) 0; moments "
          f"{res['iv_phi0_move']:.1e} of max b0 (from b0).", "",
          f"(v) interpolation error of the kernels (band-integrated yield of bin k "
          f"against the mean of k - 1, k + 1): largest {v['overall']['max_abs']:.2%},"
          f" mean {v['overall']['mean']:+.2%}, positive in "
          f"{v['overall']['share_positive']:.0%}; median |second / first "
          f"difference| {v['second_over_first_diff_median_abs']:.2f}.", "",
          "| species | largest per band (0.1 ... 10 GeV) | mean per band |",
          "|---|---|---|"]
    for sp, d in v["per_species_band"].items():
        L.append(f"| {sp} | " + " ".join(f"{x:.1%}" for x in d["max_abs"]) + " | "
                 + " ".join(f"{x:+.1%}" for x in d["mean"]) + " |")
    L += ["", "Mean per bin k = 19 ... 32: " + " ".join(f"{x:+.1%}" for x in
                                                         v["per_bin_mean"]),
          "", f"Checks: {json.dumps(checks)}", "",
          f"Cost {res['cost']['cpu_s'] / 60:.1f} core-min.", "", "Command:", "",
          f"    {res['command']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
