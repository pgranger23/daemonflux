"""Order W, W2: what the term leaves at the node, with the toy of G2.15(a2) as
committed (``stage2_toy_sphere.py`` bdddca21…; no new variant). A measurement, no
rule.

For F (eq. (3)) and Fd (the gradient g_d, reported variant of the toy), at nodes 20
and 30 km, dz 0.025 km, 360 directions: resid_V = ref - (s1 + V), read over |e1| by
direction, against the elevation e and q = (Hs / R) / tan^2 e.
- ``base --h H``: R_E, decay 4 km, lam_p 90 g/cm2, every direction. The cut of (a1)
  (field of stage 1 > 1e-3 of its largest value, |e1| >= 1% of the field) is taken
  here and held for that node in every other configuration.
- ``var --h H --R x --dec D --lam L``: one change from the base, computed on the
  held cut only. The configurations of the order: R_E x 2, 4; decay 8, 16 km; lam_p
  45 g/cm2.
Outputs (never overwritten) in ``stageB/stage2/toy_sphere/w/``.

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/w2_resid.py base --h 30
    OMP_NUM_THREADS=1 taskset -c 9 $PY tools/cascade3d/gates/w2_resid.py var --h 30 \
        --R 2 --dec 4 --lam 90
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import g2_15a as A1  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
OUT = os.path.join(N3, "c2", "solver", "stageB", "stage2", "toy_sphere", "w")
R_E = 6371.0
DZ = 0.025
VARS = ("F", "Fd", "F2", "F2d", "F0", "F1")


def run(h, R, dec, lam, dirs=None):
    p = A1.toy_params()
    t = T.SToy(R=R_E * R, dec_len_km=dec, lam_p=lam, g=p["g"], kappa=p["kappa"])
    r = t.node_field(h, DZ, [T.D_linear(A1.GAMMA)], dirs=dirs)[0]
    e = T.elevation(t)
    with np.errstate(divide="ignore"):
        q = (t.Hs / (R_E * R)) / np.tan(e) ** 2
    return t, r, e, q


def rows(t, r, e, q, cut):
    e1 = r["ref"] - r["s1"]
    out = {"dir_deg": np.degrees(t.psi[cut]).round(3).tolist(),
           "elev_deg": np.degrees(e[cut]).round(4).tolist(),
           "q": q[cut].tolist(), "e1": e1[cut].tolist(),
           "e1_over_s1": (e1[cut] / r["s1"][cut]).tolist(),
           "down": (t.oz[cut] < 0).tolist()}
    for v in VARS:
        x = np.abs(e1 - r[v])[cut] / np.abs(e1[cut])
        out["res_" + v] = x.tolist()
        i = int(np.argmax(x))
        out["max_" + v] = {"value": float(x[i]), "dir_deg": out["dir_deg"][i],
                           "elev_deg": out["elev_deg"][i], "q": out["q"][i]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("base", "var"))
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--R", type=float, default=1.0)
    ap.add_argument("--dec", type=float, default=4.0)
    ap.add_argument("--lam", type=float, default=90.0)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    c0 = time.process_time()
    if a.cmd == "base":
        path = os.path.join(OUT, f"base_h{a.h:g}.json")
        if os.path.exists(path):
            print(f"{path} exists")
            return 2
        t, r, e, q = run(a.h, 1.0, 4.0, 90.0)
        cut = A1.select(r["s1"], r["ref"] - r["s1"])
        res = {"h": a.h, "R_over_RE": 1.0, "dec_km": 4.0, "lam_p": 90.0, "dz": DZ,
               "cut_idx": np.flatnonzero(cut).tolist(), "n_cut": int(cut.sum())}
    else:
        path = os.path.join(OUT, f"var_h{a.h:g}_R{a.R:g}_dec{a.dec:g}_lam{a.lam:g}"
                            ".json")
        if os.path.exists(path):
            print(f"{path} exists")
            return 2
        base = json.load(open(os.path.join(OUT, f"base_h{a.h:g}.json")))
        idx = base["cut_idx"]
        t, r, e, q = run(a.h, a.R, a.dec, a.lam, dirs=idx)
        cut = np.zeros(t.n, bool)
        cut[idx] = True
        res = {"h": a.h, "R_over_RE": a.R, "dec_km": a.dec, "lam_p": a.lam, "dz": DZ,
               "cut": "held from the base", "n_cut": int(cut.sum())}
    res.update(rows(t, r, e, q, cut))
    res["cpu_s"] = time.process_time() - c0
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    res["sha256_toy"] = A1.sha256(os.path.abspath(T.__file__))
    with open(path, "x") as fh:
        json.dump(res, fh)
    print(path, {v: round(res["max_" + v]["value"], 5) for v in VARS},
          f"{res['cpu_s']:.0f} core-s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
