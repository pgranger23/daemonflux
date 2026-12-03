"""Order W, W1 point 5: what carries the two norms of V2b, why the 19 points at the
ground agree, and the ratio for the part of the conversion that g_d keeps.

Reads the training members of ``stageB/b3/family_part*.npz`` (the conventions agree
on the ground line nodes, V2b), as ``gates/v2_ratio.py`` does (the same vectors, the
same d_mu on the ground nodes, the same r |grad_perp m|).  Per training point:
- the shares of |d_mu m|^2 and of |grad_perp m|^2 by azimuthal order m, by energy
  bin, by cos/sin part, by nucleon, and by ground line node;
- the ratios, all over r |grad_perp m| (ground-node components):
  plain: |d_mu m| (V2b); kept: |d_mu m (1 - mu^2) / mu| (the part g_d keeps,
  d_psi m (0, Omega_x / Omega_z) / r, |d_psi m| = sin Z |d_mu m|); dropped:
  |d_mu m sqrt(1 - mu^2) / mu| (d_psi m grad theta_b, the part eq. (3) counts
  twice); each also without the ground nodes of cos Z < 0.1;
- at h = 0: the largest difference between the members of the 19 lines.
Writes ``stageB/v2_ratio/w/w1_v2b.json`` (never overwritten).

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/w1_v2b.py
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

import v2_ratio as V  # noqa: E402

OUT = os.path.join(V.SB, "v2_ratio", "w", "w1_v2b.json")


def st(x):
    x = np.asarray(x, float)
    return {"n": int(x.size), "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)), "min": float(x.min()),
            "max": float(x.max())}


def main():
    if os.path.exists(OUT):
        print(f"{OUT} exists")
        return 2
    import boundary as B
    import family_b as FB
    import g2_7
    import t1_branch_sizing as T1

    c0 = time.process_time()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    nd = B.line_nodes()
    nn = nd["kind"].size
    ng = int((nd["kind"] == 0).sum())
    cg = nd["cosz"][:ng]
    Ftr, _Fho, tr, _ho, _t = FB.load_family(V.B3)
    vecs = {tuple(m): FB.vec(f, W1, b0) for f, m in zip(Ftr, tr)}
    dim = next(iter(vecs.values())).size
    nE = np.asarray(b0).shape[1]
    lab = T1.labels(nn, nE, b0)
    if lab[0].size != dim:
        raise SystemExit("labels do not match the vector")
    node, order, part, ebin, nuc = (x.reshape(nn, -1)[:ng] for x in lab)
    pts = sorted({(m[0], m[1], m[2]) for m in tr})
    rows = []
    keys = {"order": order, "bin": ebin, "part": part, "nucleon": nuc, "node": node}
    for c, phi, h in pts:
        need = [(c, phi, h, None, 0.0)] + [(c, phi, h, d, V.L_OFF)
                                           for d in ("E", "W", "N", "S")]
        if not all(q in vecs for q in need):
            continue
        v0, vE, vW, vN, vS = (vecs[q].reshape(nn, -1)[:ng] for q in need)
        gE, gN = (vE - vW) / (2 * V.L_OFF), (vN - vS) / (2 * V.L_OFF)
        mu = V.mu_local(cg, h)
        dmu = np.gradient(v0, mu, axis=0)
        r = V.R_E + h
        g2 = gE ** 2 + gN ** 2
        den = r * np.sqrt(g2.sum())
        wk = ((1 - mu ** 2) / mu)[:, None]
        wd = (np.sqrt(1 - mu ** 2) / mu)[:, None]
        hi = (cg >= 0.1)[:, None]
        row = {"c": c, "phi": phi, "h": h,
               "plain": float(np.sqrt((dmu ** 2).sum()) / den),
               "kept": float(np.sqrt(((dmu * wk) ** 2).sum()) / den),
               "dropped": float(np.sqrt(((dmu * wd) ** 2).sum()) / den),
               "kept_cz_ge_0.1": float(np.sqrt(((dmu * wk) ** 2 * hi).sum())
                                       / (r * np.sqrt((g2 * hi).sum()))),
               "dropped_cz_ge_0.1": float(np.sqrt(((dmu * wd) ** 2 * hi).sum())
                                          / (r * np.sqrt((g2 * hi).sum())))}
        for kn, kv in keys.items():
            u = np.unique(kv)
            sd = np.array([(dmu[kv == x] ** 2).sum() for x in u]) / (dmu ** 2).sum()
            sg = np.array([g2[kv == x].sum() for x in u]) / g2.sum()
            row["share_dmu_" + kn] = dict(zip(map(str, u.tolist()), sd.round(4)
                                              .tolist()))
            row["share_grad_" + kn] = dict(zip(map(str, u.tolist()), sg.round(4)
                                               .tolist()))
        rows.append(row)
    ground = [q for q in vecs if q[2] == 0.0]
    ref = {o: vecs[(0.0, 0.0, 0.0, o, L)] for (_c, _p, _h, o, L) in ground
           if _c == 0.0 and _p == 0.0}
    dif = max(float(np.abs(vecs[q] - ref[q[3]]).max()) for q in ground)
    out = {"h0_max_difference_between_lines": dif, "n_h0_members": len(ground),
           "ratios": {k: st([r_[k] for r_ in rows]) for k in
                      ("plain", "kept", "dropped", "kept_cz_ge_0.1",
                       "dropped_cz_ge_0.1")},
           "ratios_by_h": {f"{h:g}": {k: st([r_[k] for r_ in rows if r_["h"] == h])
                                      for k in ("plain", "kept", "dropped")}
                           for h in sorted({r_["h"] for r_ in rows})},
           "by_point": rows}
    for kn in keys:
        for which in ("dmu", "grad"):
            kk = f"share_{which}_{kn}"
            labs = sorted({x for r_ in rows for x in r_[kk]}, key=float)
            out["median_" + kk] = {x: float(np.median([r_[kk].get(x, 0.0)
                                                        for r_ in rows]))
                                   for x in labs}
    out["cpu_s"] = time.process_time() - c0
    out["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    out["sha256_script"] = V.sha256(os.path.abspath(__file__))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "x") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("h0_max_difference_between_lines",
                                           "ratios")}, indent=1))
    for kn in ("order", "part", "nucleon", "bin", "node"):
        print(kn, "dmu", out["median_share_dmu_" + kn])
        print(kn, "grad", out["median_share_grad_" + kn])
    return 0


if __name__ == "__main__":
    sys.exit(main())
