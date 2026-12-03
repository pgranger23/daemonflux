"""Order V, V2b: the size of the conversion (ii) in the real members, the measured
ratio (d_mu m) / (r |grad_perp m|), in both conventions (a measurement; no rule).

Inputs (read only): the training members of ``stageB/b3/family_part*.npz`` (the
convention of the tables) and of ``stageB/b8_g214/family_in_part00of01.npz`` (the
convention "in").  For each training point (c, phi, h) of a training line (c, phi)
(c the cos Z of the ground line) whose four offset members E, W, N, S (L = 25 km)
are above the ground:
- grad_perp m = ((m_E - m_W) / 2L, (m_N - m_S) / 2L), the full registered vectors
  (``family_b.vec`` at level 1: line node, order, part, bin, nucleon over B0);
- d_mu m: the no-offset member differenced across its ground line nodes, in the
  local mu at the node's altitude (mu_h^2 = 1 - (R / (R + h))^2 (1 - c_g^2) for the
  ground node c_g), second-order differences on the uneven nodes (np.gradient);
- the ratio |d_mu m| / ((R + h) |grad_perp m|), both norms over the components of
  the ground line nodes (where d_mu m is defined), |grad_perp m|^2 = |g_E|^2 +
  |g_N|^2.
Summaries: by altitude, and by the cos Z of the ground line in [0, 0.1), [0.1, 0.2)
and >= 0.2: the median and the value that 90% of the points stay below.

Writes ``stageB/v2_ratio/ratio.json`` (never overwritten).

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/v2_ratio.py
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

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SB = os.path.join(N3, "c2", "solver", "stageB")
B3 = os.path.join(SB, "b3")
IN = os.path.join(SB, "b8_g214", "family_in_part00of01.npz")
OUT = os.path.join(SB, "v2_ratio", "ratio.json")
R_E = 6371.0
L_OFF = 25.0
CBINS = ((0.0, 0.1), (0.1, 0.2), (0.2, 1.01))


def sha256(p):
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def family_in(path, n_tr):
    d = np.load(path)
    F = [None] * n_tr
    for f, k, i in zip(d["F"], d["kind"], d["index"]):
        if str(k) == "t":
            F[int(i)] = f
    if any(f is None for f in F):
        raise SystemExit("a training member is missing from the 'in' file")
    return np.stack(F)


def mu_local(cg, h):
    k = R_E / (R_E + h)
    return np.sqrt(1.0 - k * k * (1.0 - cg * cg))


def ratios(Ftr, tr, W1, b0, nn, ground, cg):
    vecs = {}
    import family_b as FB

    for f, m in zip(Ftr, tr):
        vecs[tuple(m)] = FB.vec(f, W1, b0)
    rows = []
    pts = sorted({(m[0], m[1], m[2]) for m in tr})
    ng = int(ground.sum())
    for c, phi, h in pts:
        need = [(c, phi, h, None, 0.0)] + [(c, phi, h, d, L_OFF)
                                           for d in ("E", "W", "N", "S")]
        if not all(q in vecs for q in need):
            continue
        v0, vE, vW, vN, vS = (vecs[q].reshape(nn, -1)[:ng] for q in need)
        gE, gN = (vE - vW) / (2 * L_OFF), (vN - vS) / (2 * L_OFF)
        mu = mu_local(cg, h)
        dmu = np.gradient(v0, mu, axis=0)
        num = float(np.sqrt(np.sum(dmu ** 2)))
        den = float((R_E + h) * np.sqrt(np.sum(gE ** 2) + np.sum(gN ** 2)))
        rows.append({"c": c, "phi": phi, "h": h, "ratio": num / den,
                     "d_mu_norm": num, "r_grad_norm": den})
    return rows


def summary(rows):
    def st(x):
        x = np.asarray(x, float)
        return {"n": int(x.size), "median": float(np.median(x)) if x.size else None,
                "p90": float(np.quantile(x, 0.9)) if x.size else None}
    by_h = {f"{h:g}": st([r["ratio"] for r in rows if r["h"] == h])
            for h in sorted({r["h"] for r in rows})}
    by_c = {f"[{a:g},{b:g})": st([r["ratio"] for r in rows if a <= r["c"] < b])
            for a, b in CBINS}
    return {"all": st([r["ratio"] for r in rows]), "by_altitude_km": by_h,
            "by_cosZ_ground": by_c}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; never overwritten")
        return 2
    import boundary as B
    import family_b as FB
    import g2_7

    c0 = time.process_time()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    nd = B.line_nodes()
    nn = nd["kind"].size
    ground = nd["kind"] == 0
    if not np.all(ground[:ground.sum()]):
        raise SystemExit("the ground line nodes are not first")
    cg = nd["cosz"][ground]
    Ftr_t, _Fho, tr, _ho, tabs = FB.load_family(B3)
    Ftr_in = family_in(IN, len(tr))
    res = {"what": "|d_mu m| / ((R + h) |grad_perp m|), ground line nodes, level-1 "
                   "registered vectors; a measurement, no rule",
           "L_km": L_OFF, "cosZ_bins": CBINS, "inputs": {}, "conventions": {}}
    for name, F, src in (("table", Ftr_t, B3), ("in", Ftr_in, IN)):
        rows = ratios(F, tr, W1, b0, nn, ground, cg)
        res["conventions"][name] = {"summary": summary(rows), "by_point": rows}
    res["inputs"] = {"b3_tables": tabs,
                     "in_file": {"path": IN, "sha256": sha256(IN)},
                     "b3_parts": {os.path.basename(p): sha256(p) for p in sorted(
                         __import__("glob").glob(os.path.join(B3,
                                                              "family_part*.npz")))}}
    res["cpu_s"] = time.process_time() - c0
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    res["sha256_script"] = sha256(os.path.abspath(__file__))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "x") as fh:
        json.dump(res, fh, indent=1)
    for name in ("table", "in"):
        s = res["conventions"][name]["summary"]
        print(name, json.dumps(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
