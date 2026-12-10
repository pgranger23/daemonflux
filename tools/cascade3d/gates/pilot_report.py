"""The pilot's report (G2.16, "What the pilot reports"; a measurement, no rule):
preview-style, no verdict, never into ``gates/``.  For one vector (default 0) and the
component north, at all orders, convention "in", n = 26 + 15 (the setting):

- the term (A) in the cells, in % of K: the largest, by band, by row, by species; by
  layer (the term of one coarse layer alone); the component north alone (the only one
  solved);
- beside it the half-differences of G2.4(c1) for 25 km of the registered result
  (``--c1-json``, read only), and what the vector alone gives of the north-south one
  (the vector's coefficient moved north and south, every other coefficient at its
  node);
- H over the tangent of stage 1, layer by layer (a length in km: the largest |H| of
  the layer over the largest |dI| of the vector's stage-1 tangent in the same layer,
  at order 1), beside the horizontal reach of the layer along the line of sight for
  the rows' cos Z;
- the layer spacing halved with the term in (fine layers against coarse), beside the
  same for stage 1 alone (G2.4(c2)).

Usage::

    OMP_NUM_THREADS=1 taskset -c 4 $PY tools/cascade3d/gates/pilot_report.py \
        --pilot $S/stageB/pilot/vec_00 --outdir DIR [--c1-json FILE]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402
import lattice_in as LIN  # noqa: E402

K_EXT = 15
GATES = os.path.join(BC.S, "gates")


def load_H(pilot, k):
    tl, parts = [], []
    files = sorted(glob.glob(os.path.join(pilot, f"H{k}_part*.npz")))
    if not files:
        raise SystemExit(f"no H{k} files in {pilot}")
    for f in files:
        with np.load(f) as z:
            tl += [tuple(t) for t in json.loads(str(z["tangents"]))]
            parts.append(np.array(z["dI_layers"]))
    return tl, np.concatenate(parts, axis=1)


def main(argv=None):
    import assemble_coef as AC
    import assemble_local as AL
    import g2_14k as G14K
    import lattice_interp as LI
    import stage2_reading as RD

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--vec", type=int, default=0)
    ap.add_argument("--c1-json", default=os.path.join(GATES, "G2.4c_in",
                                                       "G2.4c_in_k15.json"))
    a = ap.parse_args(argv)
    if os.path.realpath(a.outdir).startswith(os.path.realpath(GATES)):
        raise SystemExit("the pilot's report never writes into gates/")
    md, js = (os.path.join(a.outdir, f"pilot_report_vec{a.vec:02d}_preview" + s)
              for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    n = LIN.N_REG + K_EXT
    I0, mu0, sv, ks, dirs = G14K.inputs(LIN.N_REG, K_EXT, BC.SOLVES, G14K.VIEW,
                                        G14K.SOLVES_IN)
    scale = [s_[1] for s_ in sv if s_[0] == a.vec][0]
    lat = LIN.step1(K_EXT)
    lats, _Lu = LIN.off(K_EXT)
    hl = list(AL.layer_mids("coarse"))
    hf = list(AL.layer_mids("fine"))
    u0 = LI.coef(lat, hl, "catmull_rom")
    base, parts = AC.iaz_parts(I0, mu0, sv, n, "coarse", ucoef=u0)
    st1 = base + parts.sum(axis=0)
    H = [load_H(a.pilot, k) for k in range(3)]
    grad = RD.gradient_lattice(lats, "N", a.vec)
    term = RD.term_parts(I0, mu0, H, grad, scale, "coarse")
    dK = RD.term_cells(I0, mu0, st1, term, ks)
    res = {"preview": True, "vector": a.vec, "component": "N", "n_vectors": n,
           "term_in_cells": P.move(AL.cells_from(mu0, st1 + term, ks),
                                   AL.cells_from(mu0, st1, ks)),
           "solve_scale": scale}
    # by layer: the term of one coarse layer alone
    import layers as LY

    cof = LY.coarse_of_fine()
    by_layer = []
    for l in range(len(hl)):
        # keep the fine layers of coarse layer l only
        keep = np.repeat(cof == l, 2)
        Hl = [(tl, d * keep[:, None, None, None, None]) for tl, d in H]
        tl_ = RD.term_parts(I0, mu0, Hl, grad, scale, "coarse")
        m = P.move(AL.cells_from(mu0, st1 + tl_, ks), AL.cells_from(mu0, st1, ks))
        by_layer.append({"layer": l, "h_km": hl[l], "max": m["max"], "at": m["at"]})
    res["term_by_layer"] = by_layer
    # beside it: G2.4(c1) (registered) and the vector alone, north-south
    if os.path.exists(a.c1_json):
        c1 = json.load(open(a.c1_json))
        res["G2.4c1_registered_half_differences"] = {
            k: {"max": v["max"], "at": v["at"]}
            for k, v in c1["c1"]["half_difference"].items()}
    else:
        res["G2.4c1_registered_half_differences"] = f"not found: {a.c1_json}"
    moved = {}
    for o in ("N", "S"):
        uo = LI.coef(lats[o], hl, "catmull_rom")

        def uc(l, s, ph, uo=uo):
            v = np.array(u0(l, s, ph))
            v[a.vec] = uo(l, s, ph)[a.vec]
            return v
        b_, p_ = AC.iaz_parts(I0, mu0, sv, n, "coarse", ucoef=uc)
        moved[o] = b_ + p_.sum(axis=0)
    hd = 0.5 * (moved["N"] - moved["S"]) + st1
    res["vector_alone_half_difference_NS"] = P.move(AL.cells_from(mu0, hd, ks),
                                                    AL.cells_from(mu0, st1, ks))
    # H over the stage-1 tangent of the vector, layer by layer (order 1 cos)
    st_v = [s_ for s_ in sv if s_[0] == a.vec][0]
    tl1, dIL1 = st_v[2], st_v[3]
    i1 = tl1.index((1, "c"))
    lens = []
    for l in range(len(hl)):
        keep = np.repeat(cof == l, 2)
        den = float(np.abs(dIL1[keep, i1]).max())
        num = max(float(np.abs(d[keep, tl.index((1, "c"))]).max())
                  for tl, d in H if (1, "c") in tl)
        lens.append({"layer": l, "h_km": hl[l],
                     "H_over_tangent_km": (num / den / 1e5) if den > 0 else None})
    edges = np.asarray(LY.COARSE_KM, float)
    rows_cosz = np.linspace(0.05, 0.95, 10)
    for e in lens:
        lo, hi = edges[e["layer"]], edges[e["layer"] + 1]
        th = (min(hi, 80.0) - lo)
        e["horizontal_reach_km_by_row"] = (th * np.sqrt(1 - rows_cosz ** 2)
                                           / rows_cosz).round(2).tolist()
    res["H_over_tangent"] = lens
    # the layer spacing halved, with the term in
    uf = LI.coef(lat, hf, "catmull_rom")
    bf, pf = AC.iaz_parts(I0, mu0, sv, n, "fine", hl=hf, ucoef=uf)
    st1f = bf + pf.sum(axis=0)
    termf = RD.term_parts(I0, mu0, H, grad, scale, "fine")
    res["halved_with_term"] = P.move(AL.cells_from(mu0, st1f + termf, ks),
                                     AL.cells_from(mu0, st1 + term, ks))
    res["halved_stage1_alone_c2"] = P.move(AL.cells_from(mu0, st1f, ks),
                                           AL.cells_from(mu0, st1, ks))
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    res["script_sha256"] = P.sha256(os.path.abspath(__file__))
    t = res["term_in_cells"]
    L = [f"# Pilot of stage 2, vector {a.vec}, component north — preview (a "
         "measurement, no rule, no verdict)", "",
         f"The term (A) in the cells: largest |ΔK|/K {P.fmt(t)}; per band "
         f"{np.round(t['max_per_band'], 6).tolist()}; per row "
         f"{np.round(t['max_per_row'], 6).tolist()}; per species "
         f"{np.round(t['max_per_species'], 6).tolist()}.", "",
         "By layer: " + ", ".join(f"{e['h_km']:g} km {e['max']:.2e}"
                                  for e in by_layer), "",
         "G2.4(c1) registered: "
         + json.dumps(res["G2.4c1_registered_half_differences"]),
         f"The vector alone, north-south half-difference: "
         f"{P.fmt(res['vector_alone_half_difference_NS'])}", "",
         "H over the stage-1 tangent (km) by layer: " + ", ".join(
             f"{e['h_km']:g} km {e['H_over_tangent_km']}" for e in lens), "",
         f"Layer spacing halved with the term: {P.fmt(res['halved_with_term'])}; "
         f"stage 1 alone (c2): {P.fmt(res['halved_stage1_alone_c2'])}", "",
         "Command:", "", f"    {res['command']}"]
    P.write(md, js, res, L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
