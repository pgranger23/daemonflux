"""G2.4(c) in the convention "in" at a given k (order Z, Z2): (c1) the attachment
moved by 25 km with the offset lattice "in" of ``b11_in``; (c2) the layer spacing
halved; (c3) reported, h_max 40 against 50 km.  The 26 registered vectors and the
first k extra modes; the text of G2.4(c) quoted from ``stageA/GATES_STAGE_A_1m.md``.
As ``gates/g2_4c.py`` with the "in" inputs:

- the unmoved lattice: step 1 "in", 36 altitudes (``lattice_in.step1``); the
  moved ones: ``lattice_in.off`` (vertical node as corrected under order S; L' of
  the moves down that would leave the ground in ``L_used``), the rule below the
  ground ``--below`` (default "slope", as ``g2_4c.py``; fixed by the manager before
  a gate runs);
- the cross-check: the change interpolated from the training family "in"
  (``b8_g214/family_in``); the L-scaling on the held-out lines from the held-out
  members "in";
- solves as ``g2_14k.inputs``; the scheme's reading (Catmull-Rom), the bilinear
  beside it.
Reported for (c1): the three pairs (E-W, N-S, up-down), the single moves, the
half-sums, and the up/down pair at the vertical node (s = 0) alone, i.e. with the
offset lattice changed only at s = 0.

``--preview`` writes ``<outdir>/G2.4c_in_kKK_preview.*``; never into ``gates/``;
never overwrites.

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/g2_4c_in.py --k 5 \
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
import g2_13a_in as G13I  # noqa: E402
import lattice_in as LIN  # noqa: E402

LIM_C1, LIM_C2 = 5e-3, 1e-3
H_TOL = 1e-6
OUTDIR = os.path.join(BC.S, "gates", "G2.4c_in")
L_KM = 25.0


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import g2_14k as G14K
    import g2_4c as G4
    import lattice_interp as LI

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--outdir", default=None,
                    help="required with --preview; the gate: gates/G2.4c_in")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--name", default="G2.4c_in")
    ap.add_argument("--below", choices=("slope", "unmoved", "drop"), default="slope")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--view", default=G14K.VIEW)
    ap.add_argument("--solves-in", default=G14K.SOLVES_IN)
    ap.add_argument("--b10", default=LIN.B10)
    ap.add_argument("--b11", default=LIN.B11)
    ap.add_argument("--no-cross-check", action="store_true",
                    help="skip the family cross-check (tests only)")
    a = ap.parse_args(argv)
    if a.preview and a.outdir is None:
        raise SystemExit("--preview needs --outdir")
    md, js = G13I.out_paths(a.name, a.k, a.preview, a.outdir or OUTDIR)
    text = P.gate_text("**G2.4(c) Attachment (gated).", "**G2.14")
    n = LIN.N_REG + a.k
    I0, mu0, sv, ks, dirs = G14K.inputs(LIN.N_REG, a.k, a.solves, a.view,
                                        a.solves_in)
    lat = LIN.step1(a.k, a.b10, a.b11)
    lats, Lu = LIN.off(a.k, a.b11)
    hl = list(AL.layer_mids("coarse"))
    hf = list(AL.layer_mids("fine"))
    hl40 = [min(h, 40.0) for h in hl]
    kk = [int(np.argmin(np.abs(lat[2] - h))) for h in lats["E"][2]]
    # the offset lattice must sit on altitudes of the step-1 lattice it is matched
    # to (tolerance H_TOL km); today both are the 12 coarse mids
    dh = float(np.max(np.abs(lat[2][kk] - lats["E"][2])))
    if dh > H_TOL:
        raise SystemExit(f"offset lattice altitudes differ from step 1 by {dh} km")
    U0c = lat[3][:, :, kk]
    Lr = Lu["down"][..., None]
    below = Lu["down"] < L_KM
    Uup, Udn = lats["up"][3], lats["down"][3]
    if a.below == "slope":
        Ueff = Uup - 2.0 * (Uup - Udn) * L_KM / (L_KM + Lr)
    elif a.below == "unmoved":
        Ueff = np.where(below[..., None], U0c, Udn)
    else:
        Ueff = np.where(below[..., None], Uup, Udn)
    grids = Uh = ho = None
    if not a.no_cross_check:
        Ut, Uh, tr, ho = LIN.family_in_coefs(a.k)
        grids = G4.training_du(tr, Ut, n)

    def compute(reading, cross_check):
        def cells(ucoef, which="coarse", hl_=None):
            return AC.cells(I0, mu0, sv, ks, n, which=which, hl=hl_, ucoef=ucoef)

        u0 = LI.coef(lat, hl, reading)
        ref = cells(u0)

        def c1_of(moved):
            r = {"single": {o: P.move(moved[o], ref) for o in G4.DIRS},
                 "half_difference": {}, "half_sum": {}}
            for o1, o2 in G4.PAIRS:
                r["half_difference"][f"{o1}-{o2}"] = P.move(
                    0.5 * (moved[o1] - moved[o2]) + ref, ref)
                r["half_sum"][f"{o1}-{o2}"] = P.move(
                    0.5 * (moved[o1] + moved[o2]), ref)
            return r

        def moved_lat(o, U):
            lo_ = lats[o]
            return (lo_[0], lo_[1], lo_[2], U)

        moved = {o: cells(LI.coef(moved_lat(o, Ueff if o == "down" else lats[o][3]),
                                  hl, reading)) for o in G4.DIRS}
        c1 = c1_of(moved)
        c1["single"]["down (as built, L' where below)"] = P.move(
            cells(LI.coef(lats["down"], hl, reading)), ref)
        # the vertical node alone: the up/down lattices equal to the unmoved one
        # except at s = 0
        vert = {}
        for o, U in (("up", Uup), ("down", Ueff)):
            Uv = U0c.copy()
            Uv[0] = U[0]
            vert[o] = cells(LI.coef(moved_lat(o, Uv), hl, reading))
        c1["vertical_node_up-down"] = P.move(0.5 * (vert["up"] - vert["down"]) + ref,
                                             ref)
        if cross_check:
            mv2 = {}
            for o in G4.DIRS:
                f = G4.du_func(grids[o])
                mv2[o] = cells(lambda l, s, ph, f=f: u0(l, s, ph) + f(hl[l], s, ph))
            c1["interpolated_cross_check"] = c1_of(mv2)
        c2 = P.move(cells(LI.coef(lat, hf, reading), "fine", hf), ref)
        c3 = P.move(cells(LI.coef(lat, hl40, reading), "coarse", hl40), ref)
        return c1, c2, c3

    c1, c2, c3 = compute("catmull_rom", not a.no_cross_check)
    b1, b2, b3 = compute("bilinear", False)
    c1["below_ground_rule"] = a.below
    c1["below_ground_nodes_per_layer"] = below.sum(axis=(0, 1)).tolist()
    if Uh is not None:
        c1["L_scaling_held_out_coefficients"] = G4.held_L_scaling(
            [tuple(m) for m in ho], Uh, n)
    m1 = max(v["max"] for v in c1["half_difference"].values())
    res = {"name": a.name, "convention": "in", "k": a.k, "n_vectors": n,
           "preview": a.preview, "reading": "catmull_rom",
           "limits": {"c1": LIM_C1, "c2": LIM_C2}, "c1": c1, "c2": c2, "c3": c3,
           "c1_max_half_difference": m1,
           "bilinear_reading": {"c1": b1, "c2": b2, "c3": b3},
           "solve_dirs": [d_[1] for d_ in dirs],
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "loader_sha256": P.sha256(os.path.abspath(LIN.__file__)),
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv)}
    res["offset_altitudes_max_diff_km"] = dh
    items = {f"c1 {kx}": bool(v["max"] <= LIM_C1)
             for kx, v in c1["half_difference"].items()}
    items["c2"] = bool(c2["max"] <= LIM_C2)
    ok = all(items.values())
    if not a.preview:
        res["items"] = items
        res["verdict"] = "PASS" if ok else "FAIL"
    L = G13I.header("G2.4(c) in the convention \"in\"", os.path.abspath(__file__),
                    a.preview, a.k, text)
    if not a.preview:
        L += [f"## Result: **{res['verdict']}**", "", "By item: " + "; ".join(
            f"{kx} {'within' if v else 'NOT within'}" for kx, v in items.items())
            + f"; the vertical node alone (up-down at s = 0, part of the up-down "
            f"pair) {c1['vertical_node_up-down']['max']:.3e}; (c3) reported. "
            "A fail of (c1) or (c2): to the PI.", ""]

    def pat(m):
        return (f"per band {np.round(m['max_per_band'], 5).tolist()}; per row "
                f"{np.round(m['max_per_row'], 5).tolist()}")
    L += [f"Vectors: the 26 registered and the extra modes 1..{a.k} (n = {n}); "
          "lattices \"in\" (step 1: b10_in + b11_in; offsets: b11_in); the "
          "scheme's reading (Catmull-Rom), the bilinear beside it.", "",
          f"(c1) half-differences of opposite moves by 25 km (below-ground rule "
          f"'{a.below}', nodes per layer {c1['below_ground_nodes_per_layer']}):", ""]
    for kx, v in c1["half_difference"].items():
        bi = b1["half_difference"][kx]
        ci = c1.get("interpolated_cross_check", {}).get("half_difference", {}).get(kx)
        L.append(f"- {kx}: {P.fmt(v, LIM_C1)}; cells above 0.5%: "
                 f"{v['n_above_5e-3']}; {pat(v)} (bilinear {bi['max']:.3e}, "
                 f"{bi['n_above_5e-3']} cells"
                 + (f"; interpolated from the family {ci['max']:.3e}, "
                    f"{ci['n_above_5e-3']} cells" if ci else "") + ")")
    vv = c1["vertical_node_up-down"]
    L.append(f"- the vertical node alone (up-down at s = 0): {P.fmt(vv, LIM_C1)}; "
             f"cells above 0.5%: {vv['n_above_5e-3']}")
    L += ["", "Reported: single moves and half-sums against the unmoved cells:", ""]
    for o, v in c1["single"].items():
        L.append(f"- {o}: {P.fmt(v)}")
    for kx, v in c1["half_sum"].items():
        L.append(f"- half-sum {kx}: {P.fmt(v)}")
    if "L_scaling_held_out_coefficients" in c1:
        for Lk, r in c1["L_scaling_held_out_coefficients"].items():
            L.append(f"- held-out L = {Lk} km: " + ", ".join(
                f"{x} {y:.2e}" if y is not None else f"{x} -" for x, y in r.items()))
    L += ["", f"(c2) the layer spacing halved: {P.fmt(c2, LIM_C2)}; cells above "
          f"0.1%: {c2['n_above_1e-3']}; {pat(c2)} (bilinear {b2['max']:.3e})", "",
          f"(c3) reported, h_max 40 km against 50 km: {P.fmt(c3)} (bilinear "
          f"{b3['max']:.3e})", "", "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0 if (a.preview or ok) else 1


if __name__ == "__main__":
    sys.exit(main())
