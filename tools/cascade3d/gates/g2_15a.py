"""G2.15(a1), the toy of stage 2 (code gate; registered in
``stageA/GATES_STAGE_A_1y.md``, quoted verbatim; toy ``stage2_toy.py``).

The toy: flat, directions in the (x, z) plane, the kernels of
``kernelset.toy_cascade`` (its defaults: lam_p = 90 g cm^-2, the decay rate of C
1/4e5 per cm, g = 0.25, kappa = 2) with the angular law g delta + (1 - g) vM(kappa)
in the plane; each primary reads the deficit of its own line at the top.  The field
is the intensity of C at the node per direction; e1 = reference - stage 1.  The
limits are read on the directions where the field is above 1e-3 of its largest value
and |e1| is at least 1% of the field (for (iii): the directions where that holds at
the largest scale 4L, the same set at the three scales).  Nodes h = 20 and 30 km.

- (i) forward-only kernels, D linear (as in (ii)): the source of (B) and its term at
  most 1e-12 of the field of stage 1; the first note's term alone more than 1e-3 of
  the field; and, as changed before the run (``stageA/GATES_STAGE_A_2a.md``, quoted):
  the sum of the two parts of form (A), over the larger part, falls by a factor
  between 3.5 and 4.5 at each halving of the step, from 0.2 km to 0.1, 0.05 and
  0.025 km, at both nodes (the four values and the three ratios are reported).
- (ii) D linear, the angular law: |reference - (stage 1 + (B))| at most 2% of |e1| on
  the finest grid (dz = 0.025 km), and not larger there than on the grid of twice
  the step; (A) and (B) within 2% of |e1|; the first note's term in place of (B):
  the difference more than 20% of |e1|.
- (iii) D quadratic (b = 1 + a x_t / L + a (x_t / L)^2, a = 1): the residual of
  stage 1 + (B) at L, 2L, 4L (100, 200, 400 km) falls by a factor between 3.5 and 4.5
  at each doubling (largest |residual| over the directions of the set); reported
  beside it, with no limit, the ratios over all 72 directions (no set).
- (iv) the azimuth orders in the solver's representation
  (``boundary.fourier_sectors``): Omega_perp maps m to m +- 1, Omega_z keeps m, to
  1e-14.
Pass: all four.  One result file ``gates/G2.15a/G2.15a.md`` + ``.json``, never
overwritten (``--outdir`` for a dry run).  Exit 0 pass, 1 fail, 2 refused.

Usage::

    taskset -c 8 $PY tools/cascade3d/gates/g2_15a.py [--outdir DIR]
"""

import argparse
import hashlib
import inspect
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import stage2_toy as T  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_1y.md")
COPY_CHANGE = os.path.join(S, "stageA", "GATES_STAGE_A_2a.md")
DZ_HALVINGS = (0.2, 0.1, 0.05, 0.025)
OUTDIR = os.path.join(S, "gates", "G2.15a")
GAMMA = 0.005
HS = (20.0, 30.0)
DZ_FINE, DZ_COARSE = 0.025, 0.05
QA, QL = 1.0, (100.0, 200.0, 400.0)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.15(a1) The toy of stage 2 (code gate).**")
    j = s.index("**Order T", i)
    return s[i:j].rstrip()


def change_text(path=COPY_CHANGE):
    s = open(path).read()
    i = s.index("**The change of (i), entered here before the run.**")
    j = s.index("**The readings of the toy", i)
    return s[i:j].rstrip()


def toy_params():
    import kernelset as K

    sig = inspect.signature(K.toy_cascade).parameters
    lam_p = float(sig["lam_p"].default)
    dec_len_km = 1.0 / float(sig["dec_c"].default) / 1e5
    return {"lam_p": lam_p, "dec_len_km": dec_len_km,
            "g": float(sig["g"].default), "kappa": float(sig["kappa"].default)}


def select(s1, e1):
    return (np.abs(s1) > 1e-3 * np.abs(s1).max()) & (np.abs(e1) >= 0.01 * np.abs(s1))


def part_i(p, h):
    t = T.Toy(forward_only=True, **p)
    b, db = T.boundary_linear(GAMMA)
    r = T.terms(t, h, b, db, DZ_FINE)
    s1 = np.abs(r["stage1"]).max()
    vals = []
    for dz in DZ_HALVINGS:
        ra = T.terms(t, h, b, db, dz)
        pa = max(np.abs(ra["A_parts"][0]).max(), np.abs(ra["A_parts"][1]).max())
        vals.append(float(np.abs(ra["A"]).max() / pa))
    return {"srcB_rel": r["srcB_max"] / s1,
            "termB_rel": float(np.abs(r["B"]).max() / s1),
            "A_cancel_rel": vals[-1], "A_cancel_by_step": vals,
            "A_cancel_ratios": [vals[k] / vals[k + 1] for k in range(len(vals) - 1)],
            "note1_rel": float(np.abs(r["note1"]).max() / s1)}


def part_ii(p, h):
    t = T.Toy(**p)
    b, db = T.boundary_linear(GAMMA)
    out = {}
    for name, dz in (("fine", DZ_FINE), ("coarse", DZ_COARSE)):
        r = T.terms(t, h, b, db, dz)
        ref = T.reference(t, h, b, dz)
        s1 = r["stage1"]
        e1 = ref - s1
        sel = select(s1, e1)
        ae = np.abs(e1[sel])
        out[name] = {"n_dirs": int(sel.sum()),
                     "e1_rel_max": float(np.max(ae / np.abs(s1[sel]))),
                     "B_resid": float(np.max(np.abs(ref - s1 - r["B"])[sel] / ae)),
                     "A_vs_B": float(np.max(np.abs(r["A"] - r["B"])[sel] / ae)),
                     "note1_resid_min": float(np.min(np.abs(ref - s1 - r["note1"])[sel]
                                                    / ae))}
    return out


def part_iii(p, h):
    t = T.Toy(**p)
    res = {}
    for L in QL:
        b, db = T.boundary_quadratic(QA, L)
        r = T.terms(t, h, b, db, DZ_FINE)
        ref = T.reference(t, h, b, DZ_FINE)
        res[L] = (ref - r["stage1"] - r["B"], ref - r["stage1"], r["stage1"])
    s1 = res[QL[-1]][2]
    sel = select(s1, res[QL[-1]][1])
    mx = [float(np.abs(res[L][0][sel]).max()) for L in QL]
    ma = [float(np.abs(res[L][0]).max()) for L in QL]
    return {"n_dirs": int(sel.sum()), "resid_max": mx,
            "ratios": [mx[0] / mx[1], mx[1] / mx[2]],
            "all_directions_resid_max": ma,
            "all_directions_ratios": [ma[0] / ma[1], ma[1] / ma[2]]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--copy-change", default=COPY_CHANGE)
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, "G2.15a" + s) for s in (".md", ".json"))
    for q in (md, js):
        if os.path.exists(q):
            print(f"{q} exists; never overwritten")
            return 2
    text = gate_text(a.copy)
    ctext = change_text(a.copy_change)
    p = toy_params()
    res = {"gate": "G2.15(a1)", "toy_params": p, "gamma_per_km": GAMMA,
           "nodes_km": list(HS), "dz_fine": DZ_FINE, "dz_coarse": DZ_COARSE,
           "parts": {}}
    ok = {}
    for h in HS:
        i_, ii, iii = part_i(p, h), part_ii(p, h), part_iii(p, h)
        res["parts"][str(h)] = {"i": i_, "ii": ii, "iii": iii}
        ok[f"i_{h:g}"] = bool(i_["srcB_rel"] <= 1e-12 and i_["termB_rel"] <= 1e-12
                              and all(3.5 <= q <= 4.5 for q in i_["A_cancel_ratios"])
                              and i_["note1_rel"] > 1e-3)
        f, c = ii["fine"], ii["coarse"]
        ok[f"ii_{h:g}"] = bool(f["B_resid"] <= 0.02 and f["B_resid"] <= c["B_resid"]
                               and f["A_vs_B"] <= 0.02 and f["note1_resid_min"] > 0.2
                               and f["n_dirs"] > 0)
        ok[f"iii_{h:g}"] = bool(all(3.5 <= r <= 4.5 for r in iii["ratios"])
                                and iii["n_dirs"] > 0)
    iv = T.azimuth_coupling()
    res["parts"]["iv"] = iv
    ok["iv"] = bool(all(v["expected_err"] <= 1e-14 and v["other_orders_max"] <= 1e-14
                        for v in iv.values()))
    res["ok"] = ok
    res["verdict"] = "PASS" if all(ok.values()) else "FAIL"
    res["command"] = " ".join(sys.argv)
    res["sha256"] = {"script": sha256(os.path.abspath(__file__)),
                     "toy": sha256(os.path.abspath(T.__file__))}
    L = ["# G2.15(a1): the toy of stage 2 (code gate)", "",
         "The text as registered (copy `stageA/GATES_STAGE_A_1y.md`):", "", text, "",
         "The change of (i) (copy `stageA/GATES_STAGE_A_2a.md`):", "", ctext, "",
         f"## Result: **{res['verdict']}**", "",
         f"Toy: {json.dumps(p)}; D linear: b = 1 + {GAMMA} x_t [km]; nodes h = "
         f"{list(HS)} km; grids dz = {DZ_FINE} (finest) and {DZ_COARSE} km.", ""]
    for h in HS:
        q = res["parts"][str(h)]
        i_, f, c, iii = q["i"], q["ii"]["fine"], q["ii"]["coarse"], q["iii"]
        L += [f"### h = {h:g} km", "",
              f"- (i) forward only: source of (B) {i_['srcB_rel']:.1e}, term of (B) "
              f"{i_['termB_rel']:.1e} of the field (limit 1e-12); the sum of the parts "
              "of (A) over the larger part at dz = "
              + ", ".join(f"{d:g}" for d in DZ_HALVINGS) + " km: "
              + ", ".join(f"{x:.2e}" for x in i_["A_cancel_by_step"]) + "; ratios "
              + ", ".join(f"{x:.3f}" for x in i_["A_cancel_ratios"])
              + " (limits 3.5–4.5 at each halving, as changed); the first note's "
              f"term {i_['note1_rel']:.2e} of the field (must exceed 1e-3): "
              f"{'ok' if ok[f'i_{h:g}'] else 'NOT met'}",
              f"- (ii) D linear ({f['n_dirs']} directions, |e1| up to "
              f"{f['e1_rel_max']:.1%} of the field): |ref − (stage 1 + B)| / |e1| "
              f"{f['B_resid']:.2%} (twice the step {c['B_resid']:.2%}; limit 2%); "
              f"(A) against (B) {f['A_vs_B']:.2%} (limit 2%); the first note's term "
              f"leaves at least {f['note1_resid_min']:.0%} of |e1| (must exceed 20%): "
              f"{'ok' if ok[f'ii_{h:g}'] else 'NOT met'}",
              f"- (iii) D quadratic ({iii['n_dirs']} directions): residual "
              + ", ".join(f"{x:.2e}" for x in iii["resid_max"]) + " at L = "
              + ", ".join(f"{x:g}" for x in QL) + " km; ratios "
              + ", ".join(f"{x:.3f}" for x in iii["ratios"]) + " (limits 3.5–4.5): "
              f"{'ok' if ok[f'iii_{h:g}'] else 'NOT met'}; over all 72 directions "
              "(no set, no limit): ratios "
              + ", ".join(f"{x:.3f}" for x in iii["all_directions_ratios"]), ""]
    L += ["- (iv) " + "; ".join(f"{k}: expected {v['expected_err']:.1e}, other orders "
                               f"{v['other_orders_max']:.1e}" for k, v in iv.items())
          + f" (limit 1e-14): {'ok' if ok['iv'] else 'NOT met'}", "",
          "What the gate does not show: the term in the solver's curved geometry and "
          "the size of the term in the cells.", "", "Command:", "",
          f"    {res['command']}", "",
          f"sha256: script {res['sha256']['script']}, toy {res['sha256']['toy']}", ""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
