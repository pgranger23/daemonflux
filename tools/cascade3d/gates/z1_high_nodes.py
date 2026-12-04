"""Order Z, Z1: a small measurement without a rule on the committed toy of G2.15(a3)
(``stage2_toy_form.py``, unchanged): M(A) and M(B) over |e1| on the directions read
from the ground (cut ∩ G(R_E)), at nodes 45 and 50 km, decay lengths 4 and 16 km,
dz 0.025, 360 directions, the cut of each configuration.  Writes
``stageB/stage2/toy_form_z1/z1_high_nodes.json`` (never overwritten).

Usage::

    OMP_NUM_THREADS=1 taskset -c 8-11 $PY tools/cascade3d/gates/z1_high_nodes.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import g2_15a as A1  # noqa: E402
import stage2_toy_form as TF  # noqa: E402
import stage2_toy_sphere as T  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
OUT = os.path.join(N3, "c2", "solver", "stageB", "stage2", "toy_form_z1",
                   "z1_high_nodes.json")
CONFIGS = [(h, dec) for h in (45.0, 50.0) for dec in (4.0, 16.0)]


def job(cfg):
    h, dec = cfg
    t0 = time.process_time()
    p = A1.toy_params()
    t = TF.FormToy(dec_len_km=dec, g=p["g"], kappa=p["kappa"], lam_p=p["lam_p"])
    r, = t.node_field(h, 0.025, [T.D_linear(A1.GAMMA)])
    e1 = r["ref"] - r["s1"]
    cut = A1.select(r["s1"], e1)
    G = TF.G_set(t)
    out = {"h": h, "dec_km": dec, "n_cut": int(cut.sum()),
           "n_cutG": int((cut & G).sum())}
    for sn, sel in (("cutG", cut & G), ("cut_noG", cut & ~G), ("cut", cut)):
        for v in ("A", "A0", "B", "Fd"):
            out[f"M_{v}|{sn}"] = (float(np.max(np.abs(e1 - r[v])[sel]
                                               / np.abs(e1[sel])))
                                  if sel.any() else None)
    sel = cut & G
    out["e1_over_s1_max_cutG"] = (float(np.max(np.abs(e1[sel] / r["s1"][sel])))
                                  if sel.any() else None)
    out["resA_over_s1_max_cutG"] = (float(np.max(np.abs((e1 - r["A"])[sel]
                                                        / r["s1"][sel])))
                                    if sel.any() else None)
    if sel.any():
        x = np.where(sel, np.abs(e1 - r["A"]) / np.abs(e1), -1)
        i = int(np.argmax(x))
        out["where_A_cutG"] = {"psi_deg": float(np.degrees(t.psi[i])),
                               "elev_deg": float(np.degrees(T.elevation(t)[i]))}
    out["cpu_s"] = time.process_time() - t0
    return out


def main():
    if os.path.exists(OUT):
        print(f"{OUT} exists")
        return 2
    import multiprocessing as mp

    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(job, CONFIGS, chunksize=1)
    doc = {"configs": res, "command": " ".join([os.path.basename(sys.executable)]
                                                + sys.argv),
           "sha256_script": A1.sha256(os.path.abspath(__file__)),
           "sha256_toy_form": A1.sha256(os.path.abspath(TF.__file__))}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "x") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
