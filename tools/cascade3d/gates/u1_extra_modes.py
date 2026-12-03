"""Order U, U1: the inputs of the extra modes 11 to 30 of the reading of k
(``stageA/GATES_STAGE_A_1z.md``), from the same decomposition as T1(c)
(``t1_branch_sizing.py``): the 909 training members "in", their part outside the
first 26 registered vectors, weighted by the emission share of the member's
altitude; mode j is the j-th right singular vector.

First the vectors of modes 1 to 10 are made again and compared with the stored
``vector`` of ``stageB/b9_in/extra_01.npz`` … ``extra_10.npz``: the script stops if
one differs by more than 1e-12 (sign included).  Then modes 11 to 30 are carried to
forbidden shares and deficits as in T1 (``g2_11e.carry``, ``family_b.mode_deficit``;
carriage checked to 1e-9) into ``extra_11.npz`` … ``extra_30.npz``,
``modes_11_30.json`` and ``extra_sha256_11_30.txt``, read-only.  Nothing that exists
is overwritten.

Usage::

    OPENBLAS_NUM_THREADS=4 taskset -c 8-11 $PY tools/cascade3d/gates/u1_extra_modes.py
"""

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import t1_branch_sizing as T1  # noqa: E402

FIRST, LAST = 11, 30
N = 26


def decomposition():
    """(Uw, sws, Vtw, the members' arrays) exactly as T1(c) builds them."""
    import family_b as FB
    import g2_7

    _ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(T1.B3, "basis.npz"))
    basis = bz["basis"]
    tr, _ho = FB.used_lists()
    d = np.load(os.path.join(T1.B8, "family_in_part00of01.npz"))
    Fin = {(str(k), int(i)): f for f, k, i in zip(d["F"], d["kind"], d["index"])}
    Ftr = np.stack([Fin[("t", i)] for i in range(len(tr))])
    v0, x00 = FB.vec(bz["f0"], W1, b0), FB.vec(bz["f00"], W1, b0)
    Xt = v0 + np.stack([FB.vec(f, W1, b0) for f in Ftr]) - x00
    Rt = Xt - (Xt @ basis[:N].T) @ basis[:N]
    w_t, _p = T1.emis_weight(np.array([m[2] for m in tr]))
    sw = np.sqrt(np.maximum(w_t, 0) + 1e-12)
    Uw, sws, Vtw = np.linalg.svd(sw[:, None] * Rt, full_matrices=False)
    return {"Uw": Uw, "sws": sws, "Vtw": Vtw, "sw": sw, "Xt": Xt, "Ftr": Ftr,
            "bz": bz, "W1": W1, "b0": b0, "ks_sha": ks_sha, "tr": tr}


def main():
    import boundary as B
    import family_b as FB
    import g2_11e as E
    import g2_7

    out = T1.OUT
    js = os.path.join(out, "modes_11_30.json")
    sh = os.path.join(out, "extra_sha256_11_30.txt")
    files = [os.path.join(out, f"extra_{k:02d}.npz") for k in range(FIRST, LAST + 1)]
    for p in files + [js, sh]:
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; nothing is overwritten")
    D = decomposition()
    Vtw = D["Vtw"]
    check = {}
    for k in range(1, 11):
        with np.load(os.path.join(out, f"extra_{k:02d}.npz")) as f:
            v = f["vector"]
        d = float(np.abs(Vtw[k - 1] - v).max())
        check[str(k)] = d
        if d > 1e-12:
            raise SystemExit(f"mode {k}: remade vector differs by {d} (sign included)")
    print("modes 1-10 remade:", json.dumps(check), flush=True)
    ry, _ks, _sha = g2_7.build_geometry()
    cw = B.chain_weights(ry, B.line_nodes())
    bz, W1, b0 = D["bz"], D["W1"], D["b0"]
    basis, fmodes, nus, f0, f00 = (bz[k] for k in ("basis", "fmodes", "nu", "f0",
                                                    "f00"))
    C = D["Xt"] @ basis[:N].T
    dfs, nuv = [], []
    for m in range(len(D["tr"])):
        df, nu = E.carry(f0 + D["Ftr"][m] - f00, 1.0, C[m], fmodes, nus)
        dfs.append(df)
        nuv.append(nu)
    dfs = np.stack(dfs)
    nuv = np.array(nuv)
    rec = {"n": N, "order": "as T1(c): POD of the training part outside the first 26 "
           "registered vectors, weighted per member by the emission share of its "
           "altitude", "modes_1_10_check_max_abs": check,
           "basis_sha256": T1.sha256(os.path.join(T1.B3, "basis.npz")),
           "family_in_sha256": T1.sha256(os.path.join(T1.B8,
                                                      "family_in_part00of01.npz")),
           "ks_sha256": D["ks_sha"], "modes": {}}
    lines = []
    for k in range(FIRST, LAST + 1):
        a = D["Uw"][:, k - 1] * D["sw"] / D["sws"][k - 1]
        fk = np.tensordot(a, dfs, axes=(0, 0))
        nuk = float(a @ nuv)
        err = float(np.abs(FB.vec(fk, W1, b0) - Vtw[k - 1]).max())
        if err > 1e-9:
            raise SystemExit(f"extra mode {k}: carriage {err}")
        Dc = FB.mode_deficit(fk, nuk, W1, b0, cw)
        p = os.path.join(out, f"extra_{k:02d}.npz")
        np.savez(p, Dc=Dc, f=fk, nu=np.asarray(nuk), vector=Vtw[k - 1],
                 extra_index=np.asarray(k), scale=np.asarray(1.0))
        os.chmod(p, 0o444)
        h = T1.sha256(p)
        rec["modes"][str(k)] = {"file": p, "sha256": h, "scale": 1.0,
                                "weighted_sv_rel": float(D["sws"][k - 1]
                                                         / D["sws"][0]),
                                "carry_err": err, "never_weight": nuk,
                                "max_abs": float(np.abs(Dc).max())}
        lines.append(f"{h}  {p}\n")
        print(json.dumps({"extra": k, "sha256": h[:16], "carry_err": err}),
              flush=True)
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    with open(sh, "x") as fh:
        fh.writelines(lines)
    os.chmod(js, 0o444)
    os.chmod(sh, 0o444)
    return 0


if __name__ == "__main__":
    sys.exit(main())
