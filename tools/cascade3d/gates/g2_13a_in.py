"""G2.13(a) in the convention "in" at a given k (order Z, Z2): the cells with the
lattice of half the step against the lattice of the scheme, both "in", with the 26
registered vectors and the first k extra modes.  The text of G2.13 is quoted from
``stageA/GATES_STAGE_A_1m.md``; which script is the gate's is entered before the
gate runs, not here.

- Step 1: ``b10_in`` (12 coarse altitudes) with the step 1 of ``b11_in`` (24 more);
  half the step: ``b11_in`` (12 coarse altitudes); ``gates/lattice_in.py``.
- Solves: ``stageB/solves/vec_00..25`` (scales ``stageB/b5/view``) and
  ``stageB/solves_in/extra_01..k`` (scale 1), as ``g2_14k.inputs``.
- The scheme's reading (Catmull-Rom), the bilinear beside it; coarse layers.
- Reported: the held-out members "in" (``b8_g214/family_in``) read from the
  lattices against their own coefficients (``g2_13a.coef_report``); those with a
  25 km offset read on the offset lattice "in" at their own place.

``--preview`` writes ``<outdir>/G2.13a_in_kKK_preview.md/.json`` with "preview" in
the first line; never into ``gates/``.  Never overwrites.

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/g2_13a_in.py --k 5 \
        --outdir $N3/c2/solver/stageB/preview_in_k05 --preview
"""

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402
import lattice_in as LIN  # noqa: E402

LIMIT = 5e-4
GATES = os.path.join(BC.S, "gates")
OUTDIR = os.path.join(GATES, "G2.13a_in")


def out_paths(name, k, preview, outdir):
    stem = f"{name}_k{k:02d}" + ("_preview" if preview else "")
    md, js = (os.path.join(outdir, stem + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    if preview and os.path.realpath(outdir).startswith(os.path.realpath(GATES)):
        raise SystemExit("a preview never writes into gates/")
    return md, js


def header(title, script, preview, k, text):
    L = [f"# {title}" + (f" — preview at k = {k} (no gate, no verdict)" if preview
                         else f" (k = {k})"), "",
         f"Script `{os.path.basename(script)}` sha256 {P.sha256(script)}.", ""]
    if preview:
        L += ["A preview is no run of a gate; the gate's limit is shown beside the "
              "numbers; no PASS or FAIL is given.", ""]
    return L + ["Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", text, ""]


def held_from_offset_lattice_in(lats, ho, n, reading):
    import family_b as FB
    import g2_13a as G13

    fs = {o: G13.coef_h(lats[o], reading) for o in LIN.DIRS}
    idx, out = [], []
    for q, (c, phi, h, o, L) in enumerate(ho):
        if o is None or L != 25.0:
            continue
        s = FB.alpha_of_c(c, h) / FB.alpha_of_c(0.0, h)
        idx.append(q)
        out.append(fs[o](h, s, phi)[:n])
    return idx, np.array(out)


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import g2_13a as G13
    import g2_14k as G14K
    import lattice_interp as LI

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--outdir", default=None,
                    help="required with --preview; the gate: gates/G2.13a_in")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--name", default="G2.13a_in")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--view", default=G14K.VIEW)
    ap.add_argument("--solves-in", default=G14K.SOLVES_IN)
    ap.add_argument("--b10", default=LIN.B10)
    ap.add_argument("--b11", default=LIN.B11)
    ap.add_argument("--no-held", action="store_true",
                    help="skip the held-out report (tests only)")
    a = ap.parse_args(argv)
    if a.preview and a.outdir is None:
        raise SystemExit("--preview needs --outdir")
    md, js = out_paths(a.name, a.k, a.preview, a.outdir or OUTDIR)
    text = P.gate_text("**G2.13 The lattice of coefficients", "**G2.4(c)")
    n = LIN.N_REG + a.k
    I0, mu0, sv, ks, dirs = G14K.inputs(LIN.N_REG, a.k, a.solves, a.view,
                                        a.solves_in)
    lat1 = LIN.step1(a.k, a.b10, a.b11)
    lat2 = LIN.half(a.k, a.b11)
    hl = list(AL.layer_mids("coarse"))
    mvr = {}
    for rd in ("catmull_rom", "bilinear"):
        c1 = AC.cells(I0, mu0, sv, ks, n, ucoef=LI.coef(lat1, hl, rd))
        c2 = AC.cells(I0, mu0, sv, ks, n, ucoef=LI.coef(lat2, hl, rd))
        mvr[rd] = P.move(c2, c1)
    mv = mvr["catmull_rom"]
    coef = {}
    if not a.no_held:
        Ut, Uh, tr, ho = LIN.family_in_coefs(a.k)
        ho = [tuple(m) for m in ho]
        for rd in ("catmull_rom", "bilinear"):
            for kk, lt in ((1, lat1), (2, lat2)):
                coef[f"step{kk}_{rd}"] = G13.coef_report(
                    G13.held_from_lattice(lt, ho, n, rd), Uh, ho)
        lats, _Lu = LIN.off(a.k, a.b11)
        iq, Uo = held_from_offset_lattice_in(lats, ho, n, "catmull_rom")
        d = Uo - Uh[iq]
        r = np.sqrt((d ** 2).sum(axis=1) / 53550)
        rp = np.sqrt((Uh[iq] ** 2).sum(axis=1) / 53550)
        coef["offset_lattice_25km_at_own_place"] = {
            "n_members": len(iq), "rms_diff_max": float(r.max()),
            "rms_diff_median": float(np.median(r)),
            "ratio_to_rms_projection_max": float((r / rp).max()),
            "worst_member": list(ho[iq[int(np.argmax(r))]])}
    res = {"name": a.name, "convention": "in", "k": a.k, "n_vectors": n,
           "preview": a.preview, "limit": LIMIT, "reading": "catmull_rom",
           "cells_step2_vs_step1": mv, "cells_step2_vs_step1_bilinear":
           mvr["bilinear"], "held_out_coefficients": coef,
           "solve_dirs": [d_[1] for d_ in dirs],
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "loader_sha256": P.sha256(os.path.abspath(LIN.__file__)),
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv)}
    ok = bool(mv["max"] <= LIMIT)
    if not a.preview:
        res["verdict"] = "PASS" if ok else "FAIL"
    L = header("G2.13(a) in the convention \"in\"", os.path.abspath(__file__),
               a.preview, a.k, text)
    if not a.preview:
        L += [f"## Result of (a): **{res['verdict']}** (largest |ΔK|/K {mv['max']:.3e} "
              f"against {LIMIT:g})", ""]
    mb = mvr["bilinear"]
    L += [f"Vectors: the 26 registered and the extra modes 1..{a.k} (n = {n}); "
          "lattices \"in\" (step 1: b10_in + b11_in; half the step: b11_in); the "
          "scheme's reading (Catmull-Rom), the bilinear beside it.", "",
          f"Cells with the lattice of half the step against the scheme's: largest "
          f"|ΔK|/K {P.fmt(mv, LIMIT)}; cells above 0.05%: {mv['n_above_5e-4']} "
          f"(bilinear {mb['max']:.3e}, {mb['n_above_5e-4']} cells).",
          f"Pattern (Catmull-Rom): per band {np.round(mv['max_per_band'], 6).tolist()}"
          f"; per row {np.round(mv['max_per_row'], 6).tolist()}; per species "
          f"{np.round(mv['max_per_species'], 6).tolist()}.", ""]
    for kk, v in coef.items():
        L.append(f"- held-out, {kk}: " + ", ".join(
            f"{a_}: {b_:.3e}" if isinstance(b_, float) else f"{a_}: {b_}"
            for a_, b_ in (v.items() if "n_members" in v else
                           [(x, y.get("rms_diff_max")) for x, y in v.items()])))
    L += ["", "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0 if (a.preview or ok) else 1


if __name__ == "__main__":
    sys.exit(main())
