"""Gate G2.4(c), attachment (stage B; text: ``stageA/GATES_STAGE_A_1m.md``; plan
``stageB/PHASE_B4_PLAN.md`` Q3).  No solve.

- (c1) The attachment of every node moved by L = 25 km (E, W, N, S, up, down the
  line) with the coefficients of the members with offsets built at the nodes of the
  lattice (decision 3 of ``_1w``): the offset lattice of ``stageB/b7``
  (``lattice_offset.py``; 12 coarse altitudes, registered s and phi).  A move down
  the line below the ground: the lattice holds the member at L' < L; rule
  ``--below`` (proposed "slope": the up/down half-difference there is
  (u_up - u_down') L / (L + L'); "unmoved": the impossible move takes the unmoved
  coefficient; "drop": that node's up/down half-difference is 0); the manager fixes
  it before the gate runs.  Pass: the half-difference of opposite moves at most 0.5%
  in every cell.  Reported as a cross-check: the first reading, the change of the
  coefficients interpolated from the training family (``stageB/b3`` parts; linear in
  s, periodic linear in phi, linear in h; members below the ground from the nearest
  altitude).  Reported: every single move and the half-sums against the unmoved
  cells; L = 12.5 and 50 km in coefficient space on the held-out lines (the only
  members with those L), as the rms of the half-differences against L.
- (c2) The layer spacing halved (fine layers against the coarse ones): at most 0.1%.
- (c3) Reported: h_max = 50 km against 40 km (the layers above 40 km take the
  coefficient of 40 km).
A gate run writes ``gates/G2.4c/G2.4c_n<NN>.*`` once with its verdict; ``--preview``
writes ``stageB/preview_n<NN>/`` without one.

Usage::

    taskset -c 4 $PY tools/cascade3d/gates/g2_4c.py --n 7 --preview
    taskset -c 4 $PY tools/cascade3d/gates/g2_4c.py --n N --b3 $S/stageB/b5/view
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

LIM_C1 = 5e-3
LIM_C2 = 1e-3
PAIRS = (("E", "W"), ("N", "S"), ("up", "down"))
DIRS = ("E", "W", "N", "S", "up", "down")


def training_du(tr, U, n_keep):
    """{o: (cs, phis, hs, D)} with D (nc, nphi, nh, n_keep): Δu of the training
    family on its grid; missing members (below the ground) from the nearest h."""
    idx = {tuple(m[:5]) if m[3] is not None else (m[0], m[1], m[2], None, 0.0): q
           for q, m in enumerate(tr)}
    cs = sorted({m[0] for m in tr})
    phis = sorted({m[1] for m in tr if m[0] != 1.0})
    hs = sorted({m[2] for m in tr})
    out = {}
    for o in DIRS:
        D = np.full((len(cs), len(phis), len(hs), n_keep), np.nan)
        for ic, c in enumerate(cs):
            for ip, ph in enumerate(phis):
                p0 = 0.0 if c == 1.0 else ph
                for ih, h in enumerate(hs):
                    a = idx.get((c, p0, h, None, 0.0))
                    b = idx.get((c, p0, h, o, 25.0))
                    if a is not None and b is not None:
                        D[ic, ip, ih] = U[b, :n_keep] - U[a, :n_keep]
                # nearest altitude for the missing ones
                ok = np.flatnonzero(np.isfinite(D[ic, ip, :, 0]))
                if ok.size == 0:
                    raise SystemExit(f"no member with offset {o} at c {c}")
                for ih in range(len(hs)):
                    if not np.isfinite(D[ic, ip, ih, 0]):
                        k = ok[np.argmin(np.abs(np.asarray(hs)[ok] - hs[ih]))]
                        D[ic, ip, ih] = D[ic, ip, k]
        out[o] = (np.array(cs), np.array(phis), np.array(hs), D)
    return out


def du_func(grid):
    """Δu(h, s, phi) interpolated from the training grid of one offset."""
    import family_b as FB

    cs, phis, hs, D = grid
    dphi = phis[1] - phis[0]

    def at_h(ih, s, phi):
        h = max(hs[ih], 1e-9)
        sc = np.array([FB.alpha_of_c(c, h) / FB.alpha_of_c(0.0, h) for c in cs])
        order = np.argsort(sc)
        sc, Dh = sc[order], D[order, :, ih]
        jf = (phi % 360.0) / dphi
        j0 = int(np.floor(jf)) % phis.size
        j1 = (j0 + 1) % phis.size
        tp = jf - np.floor(jf)
        Dp = (1 - tp) * Dh[:, j0] + tp * Dh[:, j1]        # (nc, n)
        i = int(np.clip(np.searchsorted(sc, s) - 1, 0, sc.size - 2))
        t = float(np.clip((s - sc[i]) / (sc[i + 1] - sc[i]), 0.0, 1.0))
        return (1 - t) * Dp[i] + t * Dp[i + 1]

    def f(h, s, phi):
        j = int(np.clip(np.searchsorted(hs, h) - 1, 0, hs.size - 2))
        t = float(np.clip((h - hs[j]) / (hs[j + 1] - hs[j]), 0.0, 1.0))
        return (1 - t) * at_h(j, s, phi) + t * at_h(j + 1, s, phi)
    return f


def held_L_scaling(ho, Uh, n):
    """rms per entry of the half-differences of opposite moves on the held-out
    lines, for L = 12.5, 25, 50 (coefficient space, first n)."""
    idx = {(m[0], m[1], m[2], m[3], m[4]): q for q, m in enumerate(ho)}
    res = {}
    for L in (12.5, 25.0, 50.0):
        r = {}
        for o1, o2 in PAIRS:
            v = [0.5 * (Uh[idx[(*k[:3], o1, L)], :n] - Uh[idx[(*k[:3], o2, L)], :n])
                 for k in idx if k[3] is None and (*k[:3], o1, L) in idx
                 and (*k[:3], o2, L) in idx]
            r[f"{o1}-{o2}"] = float(np.sqrt(np.mean(np.square(v)))) if v else None
        res[str(L)] = r
    return res


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import family_b as FB
    import g2_7

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--b7", default=os.path.join(BC.S, "stageB", "b7"))
    ap.add_argument("--below", choices=("slope", "unmoved", "drop"), default="slope")
    ap.add_argument("--name", default="G2.4c",
                    help="output name (a second preview takes another name)")
    a = ap.parse_args(argv)
    if not a.preview and a.name != "G2.4c":
        raise SystemExit("the gate writes under its own name")
    md, js = P.out_paths(a.name, a.n, a.preview, a.outdir)
    text = P.gate_text("**G2.4(c) Attachment (gated).", "**G2.14")
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    # coefficients of the family in the setting (as the lattice), first 61
    _ry, kss, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(kss)
    bz = np.load(os.path.join(a.b3, "basis.npz"))
    Ftr, Fho, tr, ho, _t = FB.load_family(FB.B3)
    nk = lat[3].shape[-1]
    off = FB.vec(bz["f0"], W1, b0) - FB.vec(bz["f00"], W1, b0)
    Ut = np.stack([FB.vec(f, W1, b0) + off for f in Ftr]) @ bz["basis"][:nk].T
    Uh = np.stack([FB.vec(f, W1, b0) + off for f in Fho]) @ bz["basis"][:nk].T
    hl = list(AL.layer_mids("coarse"))
    hf = list(AL.layer_mids("fine"))
    hl40 = [min(h, 40.0) for h in hl]
    grids = training_du(tr, Ut, nk)
    import lattice_interp as LI
    import lattice_offset as LO

    lats, Lu = LO.load(a.b7)
    kk = [int(np.argmin(np.abs(lat[2] - h))) for h in lats["E"][2]]
    U0c = lat[3][:, :, kk]                              # unmoved, coarse altitudes
    Lr = Lu["down"][..., None]
    below = Lu["down"] < LO.L_KM
    Uup, Udn = lats["up"][3], lats["down"][3]
    if a.below == "slope":
        Ueff = Uup - 2.0 * (Uup - Udn) * LO.L_KM / (LO.L_KM + Lr)
    elif a.below == "unmoved":
        Ueff = np.where(below[..., None], U0c, Udn)
    else:
        Ueff = np.where(below[..., None], Uup, Udn)

    def compute(reading, cross_check):
        def cells(ucoef, which="coarse", hl_=None):
            return AC.cells(I0, mu0, sv, ks, a.n, which=which, hl=hl_, ucoef=ucoef)

        u0 = LI.coef(lat, hl, reading)
        ref = cells(u0)

        def c1_of(moved):
            r = {"single": {o: P.move(moved[o], ref) for o in DIRS},
                 "half_difference": {}, "half_sum": {}}
            for o1, o2 in PAIRS:
                hd = 0.5 * (moved[o1] - moved[o2]) + ref
                hs_ = 0.5 * (moved[o1] + moved[o2])
                r["half_difference"][f"{o1}-{o2}"] = P.move(hd, ref)
                r["half_sum"][f"{o1}-{o2}"] = P.move(hs_, ref)
            return r

        moved_l = {}
        for o in DIRS:
            lo_ = lats[o]
            if o == "down":
                lo_ = (lo_[0], lo_[1], lo_[2], Ueff)
            moved_l[o] = cells(LI.coef(lo_, hl, reading))
        c1 = c1_of(moved_l)
        c1["single"]["down (as built, L' where below)"] = P.move(
            cells(LI.coef(lats["down"], hl, reading)), ref)
        if cross_check:
            # the first reading (interpolated from the training family)
            moved = {}
            for o in DIRS:
                f = du_func(grids[o])
                moved[o] = cells(lambda l, s, ph, f=f: u0(l, s, ph)
                                 + f(hl[l], s, ph))
            c1["interpolated_cross_check"] = c1_of(moved)
        c2 = P.move(cells(LI.coef(lat, hf, reading), "fine", hf), ref)
        c3 = P.move(cells(LI.coef(lat, hl40, reading), "coarse", hl40), ref)
        return c1, c2, c3

    # the scheme's reading (decision 1 of _1x: the Catmull-Rom cubic); the bilinear
    # reading reported beside it
    c1, c2, c3 = compute("catmull_rom", True)
    b1, b2, b3 = compute("bilinear", False)
    c1["below_ground_rule"] = a.below
    c1["below_ground_nodes_per_layer"] = below.sum(axis=(0, 1)).tolist()
    c1["L_scaling_held_out_coefficients"] = held_L_scaling(ho, Uh, a.n)
    m1 = max(v["max"] for v in c1["half_difference"].values())
    ok = bool(m1 <= LIM_C1 and c2["max"] <= LIM_C2)
    res = {"gate": "G2.4c", "n": a.n, "preview": a.preview, "reading": "catmull_rom",
           "limits": {"c1": LIM_C1, "c2": LIM_C2}, "c1": c1, "c2": c2, "c3": c3,
           "c1_max_half_difference": m1,
           "bilinear_reading": {"c1": b1, "c2": b2, "c3": b3},
           "script_sha256": P.sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    if not a.preview:
        res["verdict"] = "PASS" if ok else "FAIL"
        res["what_follows"] = ("pass" if ok else "fail of (c1) or (c2): to the PI; "
                               "the gradient source would be the next step, not "
                               "in the plan and not released")
    L = P.header("G2.4(c): attachment", os.path.abspath(__file__), a.preview, a.n,
                 text)
    if not a.preview:
        L += [f"## Result: **{res['verdict']}**", "", res["what_follows"], ""]
    L += ["The lattices are read in the scheme's setting (Catmull-Rom cubic in "
          "(s, phi), decision 1 of _1x); the bilinear reading is given beside.", "",
          "(c1) half-differences of opposite moves by 25 km, the offset lattice "
          f"(largest |ΔK|/K; below-ground rule '{a.below}', nodes per layer "
          f"{c1['below_ground_nodes_per_layer']}):", ""]
    for k, v in c1["half_difference"].items():
        ci = c1["interpolated_cross_check"]["half_difference"][k]
        bi = b1["half_difference"][k]
        L.append(f"- {k}: {P.fmt(v, LIM_C1)}; cells above 0.5%: {v['n_above_5e-3']}"
                 f" (bilinear reading {bi['max']:.3e}, {bi['n_above_5e-3']} cells; "
                 f"interpolated from the family {ci['max']:.3e}, "
                 f"{ci['n_above_5e-3']} cells)")
    L += ["", "Reported: single moves and half-sums against the unmoved cells:", ""]
    for o in DIRS:
        L.append(f"- {o}: {P.fmt(c1['single'][o])} (bilinear "
                 f"{b1['single'][o]['max']:.3e})")
    for k, v in c1["half_sum"].items():
        L.append(f"- half-sum {k}: {P.fmt(v)} (bilinear "
                 f"{b1['half_sum'][k]['max']:.3e})")
    L += ["", "L = 12.5, 25, 50 km on the held-out lines, coefficient space (rms of "
          "the half-differences, first n):", ""]
    for Lk, r in c1["L_scaling_held_out_coefficients"].items():
        L.append(f"- L = {Lk} km: " + ", ".join(
            f"{k} {v:.2e}" if v is not None else f"{k} -" for k, v in r.items()))
    L += ["", f"(c2) the layer spacing halved: {P.fmt(c2, LIM_C2)}; cells above "
          f"0.1%: {c2['n_above_1e-3']} (bilinear {b2['max']:.3e})", "",
          f"(c3) reported, h_max 40 km against 50 km: {P.fmt(c3)} (bilinear "
          f"{b3['max']:.3e})", "",
          "How (c1) is had: the members with offsets built at the nodes of the "
          "lattice (stageB/b7: L = 25 km, six directions, the 12 coarse altitudes, "
          "registered s and phi; the moves up and down on the vertical node s = 0 "
          "rebuilt in stageB/b7v as the members of the same vertical at h + L and "
          "h - L', order S), read in the scheme's setting; below the ground the "
          f"rule '{a.below}' (decision 3 of _1x). Beside it, the first reading: the "
          "change interpolated from the training family.", "",
          "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0 if (a.preview or ok) else 1


if __name__ == "__main__":
    sys.exit(main())
