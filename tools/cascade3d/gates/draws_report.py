"""Residuals of the family of the mean of K draws (stage B, phase 2; reported, no
rule): ``OUT/residuals.json`` beside ``OUT/basis.npz`` (``family_b.py basis_mean``).

- The held-out members in the setting, x = v_0 + m - m(0, 0) of the mean family;
  Δ_n = x - P_n x on the basis of the mean; the worst entry and the rms over all
  entries against n (0 .. 200).
- Δ_n of the members A and B of G2.11e (``gates/G2.11e/G2.11e.json``): worst entry
  and rms at n = 26 and 51, beside the values of draw 1.

Usage::

    taskset -c 20-23 $PY tools/cascade3d/gates/draws_report.py OUT
"""

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import g2_11e as E  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
G211E = os.path.join(N3, "c2", "solver", "gates", "G2.11e", "G2.11e.json")
N_TABLE = (7, 21, 26, 31, 36, 41, 46, 51, 100, 150, 199)


def report(bz, W1, b0, e):
    import family_b as FB

    basis = bz["basis"]
    v0, x00 = FB.vec(bz["f0"], W1, b0), FB.vec(bz["f00"], W1, b0)
    X = v0[None] + (bz["held_vectors"] - x00[None])
    worst, rms = E.residual_curves(basis, X, basis.shape[0])
    ho = json.loads(str(bz["members_held"]))
    res = {"draws": int(bz["draws"]) if "draws" in bz.files else 1,
           "worst_entry": worst.tolist(), "rms": rms.tolist(),
           "table": {str(n): [float(worst[n]), float(rms[n])] for n in N_TABLE
                     if n < worst.size}, "members": {}}
    for lab in ("A", "B"):
        i = int(e["members"][lab]["index"])
        if ho[i] != e["members"][lab]["member"]:
            raise SystemExit(f"member {lab} is not at its index")
        res["members"][lab] = {"member": ho[i]}
        for n in (26, 51):
            R, _c = E.residual_rows(basis, X[i:i + 1], n)
            res["members"][lab][str(n)] = {
                "worst_entry": float(np.abs(R).max()),
                "rms": float(np.sqrt(np.mean(R ** 2))),
                "draw1_worst_entry": float(e["ranks"][str(n)][lab]["worst_entry"]),
                "draw1_rms": float(e["ranks"][str(n)][lab]["rms_entry"])}
    return res


def main(argv=None):
    import family_b as FB
    import g2_7

    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    p = os.path.join(out, "residuals.json")
    if os.path.exists(p):
        print(f"{p} exists; never overwritten")
        return 2
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    res = report(np.load(os.path.join(out, "basis.npz")), W1, b0,
                 json.load(open(G211E)))
    with open(p, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"table": res["table"], "members": res["members"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
