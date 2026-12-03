"""Order U, U3: the lattices for the reading of k (``stageA/GATES_STAGE_A_1z.md``),
into ``stageB/b10_in/``.

At the nodes of the registered lattice (step 1: the registered s and phi) and the 12
altitudes of the coarse layers, in the convention "in" and in the tables'
convention: the node's member in the setting (decision 3), x = v_0 + m - m(0, 0);
its coefficients on the first 26 registered vectors and on the 30 extra vectors
(``stageB/b9_in/extra_KK.npz``, key ``vector``); and the squared norm of what it holds
outside the 26 and the first k extra vectors, k = 0, 5, …, 30.

``build OUT --conv in|table --part k --nparts N``: one part file.
``check OUT``: the coefficients on the registered vectors against
``b8_g214/lattice_in_coarseh`` ("in") and the registered lattice (tables'
convention) at the same nodes: largest absolute difference (limit 1e-12).

Usage::

    taskset -c 8 $PY tools/cascade3d/gates/u3_lattice_k.py build OUT --conv in \
        --part 0 --nparts 5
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

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
B3 = os.path.join(S, "stageB", "b3")
B8 = os.path.join(S, "stageB", "b8_g214")
B9 = os.path.join(S, "stageB", "b9_in")
N_REG, N_EXT = 26, 30
KS = tuple(range(0, N_EXT + 1, 5))


def extra_vectors(b9=B9):
    return np.stack([np.load(os.path.join(b9, f"extra_{k:02d}.npz"))["vector"]
                     for k in range(1, N_EXT + 1)])


def nodes():
    import assemble_local as AL
    import family_b as FB

    s, phi, _h = FB.lattice_nodes(1)
    h = np.asarray(AL.layer_mids("coarse"), float)
    pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
           for i in range(s.size)]
    return pts, s, phi, h


def cmd_build(a):
    import boundary as B
    import family_b as FB
    import g2_14 as G14
    import g2_7

    path = os.path.join(a.out, f"lattice_k_{a.conv}_part{a.part:02d}of"
                        f"{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    c0 = FB.cpu()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(B3, "basis.npz"))
    breg = bz["basis"][:N_REG]
    E = extra_vectors()
    v0, x00 = FB.vec(bz["f0"], W1, b0), FB.vec(bz["f00"], W1, b0)
    pts, s, phi, h = nodes()
    mine = pts[a.part::a.nparts]
    grid = FB.grid_a()
    Fst, _p = FB.forb_stack(grid)
    nd = B.line_nodes()
    creg = np.zeros((len(mine), N_REG))
    cext = np.zeros((len(mine), N_EXT))
    out2 = np.zeros((len(mine), len(KS)))
    for q, (i, j, k) in enumerate(mine):
        al = s[i] * FB.alpha_of_c(0.0, h[k])
        c = FB.c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
        m = (c, float(phi[j]), float(h[k]), None, 0.0)
        f = (FB.member(m, Fst, grid, nd) if a.conv == "table"
             else G14.member_conv(m, "in", Fst, grid, nd))
        if not np.all(np.isfinite(f)):
            raise SystemExit(f"node {m}: a node without a table")
        x = v0 + FB.vec(f, W1, b0) - x00
        creg[q] = breg @ x
        cext[q] = E @ x
        r = x - creg[q] @ breg
        for t, kk in enumerate(KS):
            rk = r - cext[q, :kk] @ E[:kk] if kk else r
            out2[q, t] = float(rk @ rk)
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, idx=np.array(mine), s=s, phi=phi, h=h, creg=creg, cext=cext,
             out_norm2=out2, ks=np.array(KS), conv=np.asarray(a.conv),
             cpu_s=np.asarray(FB.cpu() - c0))
    print(f"{path}: {len(mine)} nodes, {FB.cpu() - c0:.0f} core-s")
    return 0


def load(out, conv):
    """(s, phi, h, U (ns, nphi, nh, 26 + 30)) in the setting, and the outside norms
    (ns, nphi, nh, len(KS))."""
    s = phi = h = U = O = None
    for p in sorted(glob.glob(os.path.join(out, f"lattice_k_{conv}_part*.npz"))):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((s.size, phi.size, h.size, N_REG + N_EXT), np.nan)
            O = np.full((s.size, phi.size, h.size, len(KS)), np.nan)
        for (i, j, k), cr, ce, o in zip(d["idx"], d["creg"], d["cext"],
                                        d["out_norm2"]):
            U[i, j, k] = np.concatenate([cr, ce])
            O[i, j, k] = o
    if U is None or not np.all(np.isfinite(U)):
        raise SystemExit(f"lattice_k {conv} incomplete in {out}")
    return (s, phi, h, U), O


def cmd_check(a):
    import family_b as FB
    import g2_14 as G14

    res = {}
    for conv in ("in", "table"):
        (s, phi, h, U), O = load(a.out, conv)
        if conv == "in":
            ref = G14.load_conv_lattice(B8, "in", "coarseh")
            kk = [int(np.argmin(np.abs(ref[2] - x))) for x in h]
        else:
            ref = FB.load_lattice(B3, 1)
            kk = [int(np.argmin(np.abs(ref[2] - x))) for x in h]
        R = ref[3][:, :, kk, :N_REG]
        d = float(np.abs(U[..., :N_REG] - R).max())
        res[conv] = {"max_abs_vs_reference": d, "ok": bool(d <= 1e-12),
                     "rms_outside_by_k": {str(k): float(np.sqrt(O[..., t].mean()))
                                          for t, k in enumerate(KS)}}
    p = os.path.join(a.out, "check.json")
    with open(p, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0 if all(r["ok"] for r in res.values()) else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("out")
    ap.add_argument("--conv", choices=("in", "table"))
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args(argv)
    return cmd_build(a) if a.cmd == "build" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
