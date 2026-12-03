"""Gate G2.13(a), the lattice of coefficients (stage B; text:
``stageA/GATES_STAGE_A_1m.md``; plan ``stageB/PHASE_B4_PLAN.md`` Q2).  No solve.

- The node-local cells (coarse layers) with the lattice of the scheme (step 1,
  ``stageB/b3``) and with the lattice of half the step (step 2, ``stageB/b6``) differ
  by at most 0.05% of K in every cell.
- Reported with it: the coefficients of the 228 held-out members read from the
  lattice against their own projections on the basis (``coef_held_setting``, the
  setting of decision 3), first n: read at the lattice coordinates of their line,
  s = alpha(c, h)/alpha(0, h), phi, h (linear in h between lattice altitudes: 35 km
  is not a lattice altitude).  The 12 members without offset measure the lattice
  itself; the 216 with an offset add the offset (the lattice holds members without
  offset).  Rms per entry of the difference (the basis is orthonormal) and its ratio
  to the rms of the projection.
A gate run writes ``gates/G2.13a/G2.13a_n<NN>.*`` once with its verdict;
``--preview`` writes ``stageB/preview_n<NN>/`` without one.

Usage::

    taskset -c 4 $PY tools/cascade3d/gates/g2_13a.py --n 7 --preview
    taskset -c 4 $PY tools/cascade3d/gates/g2_13a.py --n N --b3 $S/stageB/b5/view
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402

LIMIT = 5e-4
B6 = os.path.join(BC.S, "stageB", "b6")


def coef_h(lat, reading):
    """u(h, s, phi) in the given reading of (s, phi) (``lattice_interp``), linear in
    h between the lattice altitudes (exact at a node)."""
    import lattice_interp as LI

    f = {"bilinear": LI.bilinear, "catmull_rom": LI.catmull_rom}[reading]
    hh = lat[2]

    def u(h, s, phi):
        k = int(np.argmin(np.abs(hh - h)))
        if abs(hh[k] - h) <= 1e-6:
            return f(lat, s, phi, k)
        j = int(np.clip(np.searchsorted(hh, h) - 1, 0, hh.size - 2))
        t = (h - hh[j]) / (hh[j + 1] - hh[j])
        return (1 - t) * f(lat, s, phi, j) + t * f(lat, s, phi, j + 1)
    return u


def held_from_lattice(lat, ho, n, reading="catmull_rom"):
    """(228, n) coefficients of the held-out members read from the lattice."""
    import family_b as FB

    u = coef_h(lat, reading)
    out = []
    for c, phi, h, _o, _L in ho:
        s = FB.alpha_of_c(c, h) / FB.alpha_of_c(0.0, h) if h > 0 else 0.0
        out.append(u(h, s, phi)[:n])
    return np.array(out)


def held_from_offset_lattice(b7, ho, n, reading="catmull_rom"):
    """The held-out members with a 25 km offset read at their own place on the
    offset lattice (R1; linear in h between its 12 altitudes); (indices, (k, n))."""
    import family_b as FB
    import lattice_offset as LO

    lats, _Lu = LO.load(b7)
    fs = {o: coef_h(lats[o], reading) for o in LO.DIRS}
    idx, out = [], []
    for q, (c, phi, h, o, L) in enumerate(ho):
        if o is None or L != LO.L_KM:
            continue
        s = FB.alpha_of_c(c, h) / FB.alpha_of_c(0.0, h)
        idx.append(q)
        out.append(fs[o](h, s, phi)[:n])
    return idx, np.array(out)


def coef_report(Ul, Up, ho):
    d = Ul - Up
    dim = 53550
    rms_d = np.sqrt((d ** 2).sum(axis=1) / dim)
    rms_p = np.sqrt((Up ** 2).sum(axis=1) / dim)
    noo = np.array([m[3] is None for m in ho])
    res = {}
    for key, sel in (("no_offset", noo), ("offset", ~noo)):
        r = rms_d[sel]
        k = int(np.flatnonzero(sel)[np.argmax(r)])
        res[key] = {"n_members": int(sel.sum()), "rms_diff_max": float(r.max()),
                    "rms_diff_median": float(np.median(r)),
                    "worst_member": list(ho[k]),
                    "ratio_to_rms_projection_max": float((r / rms_p[sel]).max()),
                    "max_abs_coef_diff": float(np.abs(d[sel]).max())}
    return res


def main(argv=None):
    import assemble_local as AL
    import family_b as FB

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--b6", default=B6)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--b7", default=os.path.join(BC.S, "stageB", "b7"))
    ap.add_argument("--name", default="G2.13a",
                    help="output name (a second preview takes another name)")
    a = ap.parse_args(argv)
    if not a.preview and a.name != "G2.13a":
        raise SystemExit("the gate writes under its own name")
    md, js = P.out_paths(a.name, a.n, a.preview, a.outdir)
    text = P.gate_text("**G2.13 The lattice of coefficients", "**G2.4(c)")
    I0, mu0, sv, lat1, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    lat2 = FB.load_lattice(a.b6, 2)
    import assemble_coef as AC
    import lattice_interp as LI

    hl = list(AL.layer_mids("coarse"))
    mvr = {}
    for rd in ("catmull_rom", "bilinear"):
        c1 = AC.cells(I0, mu0, sv, ks, a.n, ucoef=LI.coef(lat1, hl, rd))
        c2 = AC.cells(I0, mu0, sv, ks, a.n, ucoef=LI.coef(lat2, hl, rd))
        mvr[rd] = P.move(c2, c1)
    mv = mvr["catmull_rom"]                 # the scheme's reading (decision 1)
    bz = np.load(os.path.join(a.b3, "basis.npz"))
    ho = [tuple(m) for m in json.loads(str(bz["members_held"]))]
    Up = bz["coef_held_setting"][:, :a.n]
    coef = {f"step{k}_{rd}": coef_report(held_from_lattice(lt, ho, a.n, rd), Up, ho)
            for rd in ("catmull_rom", "bilinear") for k, lt in ((1, lat1), (2, lat2))}
    if os.path.exists(os.path.join(a.b7, "lattice_off_part00of10.npz")):
        iq, Uo = held_from_offset_lattice(a.b7, ho, a.n)
        d = Uo - Up[iq]
        r = np.sqrt((d ** 2).sum(axis=1) / 53550)
        rp = np.sqrt((Up[iq] ** 2).sum(axis=1) / 53550)
        coef["offset_lattice_25km_at_own_place"] = {
            "n_members": len(iq), "rms_diff_max": float(r.max()),
            "rms_diff_median": float(np.median(r)),
            "ratio_to_rms_projection_max": float((r / rp).max()),
            "worst_member": list(ho[iq[int(np.argmax(r))]])}
    ok = bool(mv["max"] <= LIMIT)
    res = {"gate": "G2.13a", "n": a.n, "preview": a.preview, "limit": LIMIT,
           "reading": "catmull_rom", "cells_step2_vs_step1": mv,
           "cells_step2_vs_step1_bilinear": mvr["bilinear"],
           "held_out_coefficients": coef,
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "lattice_step2_parts": sorted(os.path.basename(p) for p in
                                         __import__("glob").glob(os.path.join(
                                             a.b6, "lattice_step2_part*.npz"))),
           "command": " ".join(sys.argv)}
    if not a.preview:
        res["verdict"] = "PASS" if ok else "FAIL"
    L = P.header("G2.13(a): the lattice of coefficients", os.path.abspath(__file__),
                 a.preview, a.n, text)
    if not a.preview:
        L += [f"## Result: **{res['verdict']}**", ""]
    mb = mvr["bilinear"]
    L += ["The lattices are read in the scheme's setting (Catmull-Rom cubic in "
          "(s, phi), decision 1 of _1x); the bilinear reading is given beside.", "",
          f"Cells with the lattice of half the step against the scheme's: largest "
          f"|ΔK|/K {P.fmt(mv, LIMIT)}; cells above 0.05%: {mv['n_above_5e-4']} "
          f"(bilinear reading {mb['max']:.3e}, {mb['n_above_5e-4']} cells); "
          "largest per band " + ", ".join(f"{x:.1e}" for x in mv["max_per_band"])
          + "; per row " + ", ".join(f"{x:.1e}" for x in mv["max_per_row"]) + ".",
          "", "Reported: coefficients of the held-out members read from the lattice "
          f"against their own projections (first {a.n}; rms per entry of the "
          "difference, units of B0):", ""]
    for st, r in coef.items():
        if st == "offset_lattice_25km_at_own_place":
            L.append(f"- 25 km members read at their own place on the offset "
                     f"lattice ({r['n_members']}): largest {r['rms_diff_max']:.2e}, "
                     f"median {r['rms_diff_median']:.2e}, largest ratio "
                     f"{r['ratio_to_rms_projection_max']:.2e}; worst "
                     f"{tuple(r['worst_member'])}")
            continue
        for key, v in r.items():
            L.append(f"- {st}, {key} ({v['n_members']}): largest "
                     f"{v['rms_diff_max']:.2e}, median {v['rms_diff_median']:.2e}, "
                     "largest ratio to the rms of the projection "
                     f"{v['ratio_to_rms_projection_max']:.2e}; worst "
                     f"{tuple(v['worst_member'])}")
    L += ["", "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0 if (a.preview or ok) else 1


if __name__ == "__main__":
    sys.exit(main())
