"""T1 of phase 1b: the K measure calibrated on G2.4(a) and G2.4(b) (reported).

``$N3/c2/solver/stageA/PHASE_1B_PLAN.md``, T1.  Writes ``OUTDIR/t1_calib.md`` /
``.json`` (never overwritten).

Pair (a): cap of 10 deg on grid A minus grid B (h = 0, ``sky/``); solver cells
``caps_M8/cap10_A`` against ``cap10_B``.  Pair (b): per cell the cap of 10 deg on the
15 km tables (``sky15/``, grid 5 x 2.5, half-width 15) flat-shifted by
d(c, phi) = alpha(c, 15 km) (sin phi, cos phi), synthesised at phi and averaged over
4 values of phi in the azimuth bin, minus cap10_A at h = 0; solver cells
``caps15_M8/V_A`` against ``caps_M8/cap10_A``.  Moves relative: dK / K with K of the
solver's reference cells (B, resp. A).
"""

import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import kmeasure as KM  # noqa: E402

N3 = KM.N3
S = os.path.join(N3, "c2", "solver")
OUTDIR = os.path.join(S, "stageA", "t1")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpu():
    t = os.times()
    return t.user + t.system


def cap_forbidden(B, grid, sky, h_ref, radius=10.0, shift=(0.0, 0.0), cache=None):
    W = grid.cap_weights(radius, shift=shift)
    f = None
    for p in np.flatnonzero(W):
        key = (sky, float(grid.x[p]), float(grid.y[p]))
        if cache is not None and key in cache:
            a = cache[key]
        else:
            t = B.SkyTable.load(B.table_path(sky, (grid.x[p], grid.y[p]), h_ref))
            grid.check_table(t, p)
            a = 1.0 - np.asarray(t.allowed, float)
            if cache is not None:
                cache[key] = a
        f = W[p] * a if f is None else f + W[p] * a
    return f


def summary(rel, label):
    a = np.abs(rel)
    i = np.unravel_index(np.argmax(a), a.shape)
    return {"label": label, "max": float(a[i]),
            "at": {"species": int(i[0]), "band": int(i[1]), "row": int(i[2]),
                   "az": int(i[3])},
            "n_above_0p5pct": int(np.sum(a > 0.005)),
            "n_above_0p1pct": int(np.sum(a > 0.001)),
            "per_row_max": a.max(axis=(0, 1, 3)).tolist(),
            "per_band_max": a.max(axis=(0, 2, 3)).tolist()}


def main():
    import boundary as B
    import shift_cells as SC

    os.makedirs(OUTDIR, exist_ok=True)
    md, js = (os.path.join(OUTDIR, "t1_calib" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
    c0, w0 = cpu(), time.time()
    km = KM.KMeasure()
    sky0 = os.path.join(S, "sky")
    sky15 = os.path.join(S, "sky15")
    gA = B.LocationGrid((5.0, 2.5), 10.0)
    gB = B.LocationGrid((5.0, 1.25), 10.0)
    g15 = B.LocationGrid((5.0, 2.5), 15.0)
    cache = {}
    fA = cap_forbidden(B, gA, sky0, 0.0, cache=cache)
    fB = cap_forbidden(B, gB, sky0, 0.0, cache=cache)
    cells = {k: np.load(os.path.join(S, p)) for k, p in (
        ("A", "caps_M8/cap10_A/cells_M8.npz"), ("B", "caps_M8/cap10_B/cells_M8.npz"),
        ("V", "caps15_M8/V_A/cells_M8.npz"))}
    K = {k: v["phi_cut"] / v["phi_0"][..., None] for k, v in cells.items()}
    # pair (a)
    dKa = km.dK(fA - fB)
    est_a = dKa / K["B"]
    sol_a = cells["A"]["phi_cut"] / cells["B"]["phi_cut"] - 1
    # pair (b): shifted 15 km caps per chain and azimuth bin
    fbA = km.fbins(fA)                                    # (7, 12, nr)
    nodes = km.nodes
    edges = np.linspace(0.0, 360.0, 13)
    fb15 = np.zeros_like(fbA)
    msyn = np.arange(KM.M + 1)
    for j, c in enumerate(km.cosz):
        (n0, n1), (a0, a1) = km.nw[j]
        for a in range(12):
            acc = 0.0
            for q in range(4):
                ph = edges[a] + (q + 0.5) * 7.5
                d = SC.displacement(c, ph)
                f15 = cap_forbidden(B, g15, sky15, 15.0, shift=(float(d[0]),
                                                               float(d[1])),
                                    cache=cache)
                fl = a0 * f15[n0] + a1 * f15[n1]          # (36, nr)
                cc, ss = B.fourier_sectors(fl, KM.M, axis=0)
                pr = np.radians(ph)
                acc = acc + (np.cos(msyn * pr) @ cc + np.sin(msyn * pr) @ ss) / 4.0
            fb15[j, a] = acc
    dKb = km.to_rows(km.dK_chains(fb15 - fbA))
    est_b = dKb / K["A"]
    sol_b = cells["V"]["phi_cut"] / cells["A"]["phi_cut"] - 1
    res = {}
    for name, est, sol in (("a", est_a, sol_a), ("b", est_b, sol_b)):
        es, ss_ = summary(est, "estimate"), summary(sol, "solver")
        rows_low = slice(0, 5)
        res[name] = {"estimate": es, "solver": ss_,
                     "ratio_max_est_over_solver": es["max"] / ss_["max"],
                     "sign_agreement_cells_above_0p1pct": float(np.mean(
                         np.sign(est[np.abs(sol) > 1e-3])
                         == np.sign(sol[np.abs(sol) > 1e-3])))
                     if np.any(np.abs(sol) > 1e-3) else None,
                     "corr_rows_below_0p5": float(np.corrcoef(
                         est[:, :, rows_low].ravel(),
                         sol[:, :, rows_low].ravel())[0, 1]),
                     "rms_est": float(np.sqrt(np.mean(est ** 2))),
                     "rms_sol": float(np.sqrt(np.mean(sol ** 2)))}
    cost = {"cpu_s": cpu() - c0, "wall_s": time.time() - w0}
    res["cost"] = cost
    res["inputs"] = {k: sha(os.path.join(S, p)) for k, p in (
        ("cap10_A", "caps_M8/cap10_A/cells_M8.npz"),
        ("cap10_B", "caps_M8/cap10_B/cells_M8.npz"),
        ("V_A", "caps15_M8/V_A/cells_M8.npz"))}
    res["yields_sha256"] = sha(KM.YIELDS)
    res["command"] = " ".join(sys.argv)
    np.savez(os.path.join(OUTDIR, "t1_calib.npz"), est_a=est_a, sol_a=sol_a,
             est_b=est_b, sol_b=sol_b, dKa=dKa, dKb=dKb)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    sp = ("nue", "antinue", "numu", "antinumu")
    L = ["# T1: the K measure against the solver on G2.4(a) and G2.4(b)", "",
         "Relative moves of the cells (4800: species x 10 bands x 10 rows x 12 "
         "azimuth bins).", ""]
    for name, lab in (("a", "G2.4(a): grid A against grid B, h = 0"),
                      ("b", "G2.4(b): 15 km (direct shifted caps) against 0")):
        r = res[name]
        L += [f"## Pair ({name}): {lab}", "",
              "| | largest | cell (species, band, row, az) | > 0.5% | > 0.1% | rms |",
              "|---|---|---|---|---|---|"]
        for k in ("estimate", "solver"):
            s = r[k]
            at = s["at"]
            L.append(f"| {k} | {s['max']:.3%} | {sp[at['species']]}, {at['band']}, "
                     f"{at['row']}, {at['az']} | {s['n_above_0p5pct']} | "
                     f"{s['n_above_0p1pct']} | {r['rms_' + k[:3]]:.2e} |")
        L += ["", f"Ratio of the largest moves (estimate / solver): "
              f"{r['ratio_max_est_over_solver']:.2f}; sign agreement in the cells "
              f"where the solver moves > 0.1%: {r['sign_agreement_cells_above_0p1pct']}"
              f"; correlation over rows cos Z < 0.5: {r['corr_rows_below_0p5']:.3f}.",
              "", "Largest per row (cos Z 0-0.1 ... 0.9-1):", "",
              "- estimate: " + " ".join(f"{v:.2%}"
                                         for v in r["estimate"]["per_row_max"]),
              "- solver: " + " ".join(f"{v:.2%}" for v in r["solver"]["per_row_max"]),
              "",
              "Largest per band (0.1 ... 10 GeV):", "",
              "- estimate: " + " ".join(f"{v:.2%}"
                                         for v in r["estimate"]["per_band_max"]),
              "- solver: " + " ".join(f"{v:.2%}"
                                       for v in r["solver"]["per_band_max"]),
              ""]
    L += [f"Cost {cost['cpu_s'] / 60:.1f} core-min.", "", "Command:", "",
          f"    {res['command']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
