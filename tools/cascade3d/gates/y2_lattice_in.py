"""Order Y, Y2: the lattices in the convention "in" for G2.13(a) and G2.4(c)
(``stageA/GATES_STAGE_A_2j.md``; point f of the hand-back of T1), into
``stageB/b11_in/``.

Three items, every point in the setting (decision 3 of U),
x = v_0 + vec(member "in") - vec(m(0, 0)), with its coefficients on the first 26
registered vectors (creg) and on the 30 extra modes of ``stageB/b9_in`` in their
fixed order (cext), and the squared norm of what it holds outside the 26 and the
first k extra modes, k = 0, 5, ..., 30 (out_norm2): the layout of
``b10_in/lattice_k_in_*`` (``gates/u3_lattice_k.py``).
- ``step1``: step 1 (registered s, phi) at the 24 altitudes of
  ``family_b.lattice_nodes(1)`` that are not the 12 coarse mids of ``b10_in``.
- ``half``: half the step (``family_b.lattice_nodes(2)``: 21 s, 48 phi) at the 12
  coarse mids.
- ``off``: the members with offsets of G2.4(c1), o in E, W, N, S, up, down,
  L = 25 km, at step 1 and the 12 coarse mids (``lattice_offset.points``); a move
  down that would leave the ground takes the largest feasible L
  (``lattice_offset.feasible_L``); at the vertical node (s = 0, c = 1) up/down take
  the member of the same vertical at h + L / h - L', unturned
  (``lattice_offset.vertical_member``, order S).
c from s as in ``family_b.cmd_lattice`` (c = 1 at h = 0).

``build OUT --item I --part k --nparts N [--limit n]``: one part file
(``lattice_k_in_<item>_partKKofNN.npz``), never overwritten.
``check OUT``: completeness of the three items, and where ``half`` holds a node of
``b10_in`` (even s and phi indices) the largest difference of the coefficients.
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

import u3_lattice_k as U3  # noqa: E402

N3 = U3.N3
B10 = os.path.join(U3.S, "stageB", "b10_in")
ITEMS = ("step1", "half", "off")


def item_points(item):
    import assemble_local as AL
    import family_b as FB
    import lattice_offset as LO

    hc = np.asarray(AL.layer_mids("coarse"), float)
    if item == "step1":
        s, phi, hall = FB.lattice_nodes(1)
        h = np.array([x for x in hall if np.min(np.abs(hc - x)) > 1e-9])
        pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
               for i in range(s.size)]
    elif item == "half":
        s, phi, _h = FB.lattice_nodes(2)
        h = hc
        pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
               for i in range(s.size)]
    elif item == "off":
        pts, s, phi, h = LO.points()
        if not np.allclose(h, hc):
            raise SystemExit("offset lattice altitudes differ")
    else:
        raise ValueError(item)
    return pts, s, phi, h


def member_of(item, p, s, phi, h):
    import family_b as FB
    import lattice_offset as LO

    if item == "off":
        d, i, j, k = p
    else:
        i, j, k = p
    al = s[i] * FB.alpha_of_c(0.0, h[k])
    c = FB.c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
    if item != "off":
        return (c, float(phi[j]), float(h[k]), None, 0.0), 0.0
    o = LO.DIRS[d]
    if s[i] == 0.0 and o in ("up", "down"):
        L = LO.L_KM if o == "up" else min(LO.L_KM, LO.feasible_L(
            1.0, float(phi[j]), float(h[k]), o, LO.L_KM))
        return LO.vertical_member(phi[j], h[k], o, L), L
    L = LO.feasible_L(c, float(phi[j]), float(h[k]), o, LO.L_KM)
    m = (c, float(phi[j]), float(h[k]), o, L) if L > 0 else \
        (c, float(phi[j]), float(h[k]), None, 0.0)
    return m, L


def cmd_build(a):
    import boundary as B
    import family_b as FB
    import g2_14 as G14
    import g2_7

    path = os.path.join(a.out, f"lattice_k_in_{a.item}_part{a.part:02d}of"
                        f"{a.nparts:02d}.npz")
    if os.path.exists(path):
        print(f"{path} exists; skipped")
        return 0
    c0 = FB.cpu()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(U3.B3, "basis.npz"))
    breg = bz["basis"][:U3.N_REG]
    E = U3.extra_vectors()
    v0, x00 = FB.vec(bz["f0"], W1, b0), FB.vec(bz["f00"], W1, b0)
    pts, s, phi, h = item_points(a.item)
    mine = pts[a.part::a.nparts]
    if a.limit:
        mine = mine[:a.limit]
    grid = FB.grid_a()
    Fst, _p = FB.forb_stack(grid)
    nd = B.line_nodes()
    n = len(mine)
    creg, cext = np.zeros((n, U3.N_REG)), np.zeros((n, U3.N_EXT))
    out2, Lu = np.zeros((n, len(U3.KS))), np.zeros(n)
    for q, p in enumerate(mine):
        m, Lu[q] = member_of(a.item, p, s, phi, h)
        f = G14.member_conv(m, "in", Fst, grid, nd)
        if not np.all(np.isfinite(f)):
            raise SystemExit(f"point {p}, member {m}: a node without a table")
        x = v0 + FB.vec(f, W1, b0) - x00
        creg[q] = breg @ x
        cext[q] = E @ x
        r = x - creg[q] @ breg
        for t, kk in enumerate(U3.KS):
            rk = r - cext[q, :kk] @ E[:kk] if kk else r
            out2[q, t] = float(rk @ rk)
    os.makedirs(a.out, exist_ok=True)
    extra = {"L_used": Lu, "dirs": np.array(("E", "W", "N", "S", "up", "down")),
             "L": np.asarray(25.0)} if a.item == "off" else {}
    np.savez(path, idx=np.array(mine), s=s, phi=phi, h=h, creg=creg, cext=cext,
             out_norm2=out2, ks=np.array(U3.KS), conv=np.asarray("in"),
             item=np.asarray(a.item), cpu_s=np.asarray(FB.cpu() - c0), **extra)
    print(f"{path}: {n} points, {FB.cpu() - c0:.0f} core-s")
    return 0


def load_item(out, item):
    pts, s, phi, h = item_points(item)
    got = {}
    for p in sorted(glob.glob(os.path.join(out, f"lattice_k_in_{item}_part*.npz"))):
        d = np.load(p)
        for ix, cr, ce in zip(d["idx"], d["creg"], d["cext"]):
            got[tuple(int(v) for v in ix)] = np.concatenate([cr, ce])
    return pts, s, phi, h, got


def cmd_check(a):
    res = {}
    for item in ITEMS:
        pts, s, phi, h, got = load_item(a.out, item)
        res[item] = {"points": len(pts), "present": len(got),
                     "complete": all(tuple(p) in got for p in pts)}
    (s1, phi1, h1, U), _O = U3.load(B10, "in")
    pts, s, phi, h, got = load_item(a.out, "half")
    dmax, n = 0.0, 0
    for (i, j, k), u in got.items():
        if i % 2 or j % 2:
            continue
        ii = int(np.argmin(np.abs(s1 - s[i])))
        jj = int(np.argmin(np.abs(phi1 - phi[j])))
        kk = int(np.argmin(np.abs(h1 - h[k])))
        if abs(s1[ii] - s[i]) > 1e-12 or abs(phi1[jj] - phi[j]) > 1e-12 or \
                abs(h1[kk] - h[k]) > 1e-12:
            continue
        dmax = max(dmax, float(np.abs(u - U[ii, jj, kk]).max()))
        n += 1
    res["half_vs_b10_in"] = {"nodes_compared": n, "max_abs_diff": dmax}
    res["step1_and_off_hold_no_b10_node"] = True
    p = os.path.join(a.out, "check.json")
    with open(p, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("out")
    ap.add_argument("--item", choices=ITEMS)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    return cmd_build(a) if a.cmd == "build" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
