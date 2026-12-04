"""Loaders of the lattices in the convention "in" with the extra modes (order Z, Z2):
the layouts of ``stageB/b10_in/lattice_k_in_*`` (``u3_lattice_k.py``: step 1 at the
12 coarse altitudes) and ``stageB/b11_in/lattice_k_in_{step1,half,off}_*``
(``y2_lattice_in.py``).  Every point holds ``creg`` (the 26 registered vectors) and
``cext`` (the 30 extra modes, fixed order), already in the setting
(x = v0 + m - m(0, 0)); a lattice "at k" carries the columns creg[:26] + cext[:k]
(the order of the vectors in the cells: registered 0..25, then extra 1..k).

- ``step1(k)``: (s, phi, h, U), h the 36 altitudes of ``family_b.lattice_nodes(1)``
  (12 from ``b10_in``, 24 from ``b11_in``);
- ``half(k)``: the lattice of half the step at the 12 coarse altitudes;
- ``off(k)``: ({dir: (s, phi, h, U)}, {dir: L_used (s, phi, h)}), the members with
  offsets of G2.4(c1) (L = 25 km; the vertical node as corrected under order S is
  in the files).
Each refuses an incomplete lattice.
"""

import glob
import os

import numpy as np

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SB = os.path.join(N3, "c2", "solver", "stageB")
B10 = os.path.join(SB, "b10_in")
B11 = os.path.join(SB, "b11_in")
N_REG, N_EXT = 26, 30
DIRS = ("E", "W", "N", "S", "up", "down")


def cols(k):
    if not 0 <= k <= N_EXT:
        raise ValueError(f"k = {k} outside 0..{N_EXT}")
    return list(range(N_REG)) + list(range(N_REG, N_REG + k))


def _parts(pattern):
    ps = sorted(glob.glob(pattern))
    if not ps:
        raise SystemExit(f"no files {pattern}")
    return ps


def _grid(pattern, k):
    s = phi = h = U = None
    for p in _parts(pattern):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((s.size, phi.size, h.size, N_REG + k), np.nan)
        c = np.concatenate([d["creg"], d["cext"]], axis=1)[:, cols(k)]
        for (i, j, kk), u in zip(d["idx"], c):
            U[i, j, kk] = u
    if not np.all(np.isfinite(U)):
        raise SystemExit(f"incomplete lattice {pattern}")
    return s, phi, h, U


def step1(k, b10=B10, b11=B11):
    a = _grid(os.path.join(b10, "lattice_k_in_part*.npz"), k)
    b = _grid(os.path.join(b11, "lattice_k_in_step1_part*.npz"), k)
    if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
        raise SystemExit("step 1: the two sources differ in s or phi")
    h = np.concatenate([a[2], b[2]])
    if np.unique(np.round(h, 9)).size != h.size:
        raise SystemExit("step 1: an altitude is in both sources")
    o = np.argsort(h)
    U = np.concatenate([a[3], b[3]], axis=2)[:, :, o]
    return a[0], a[1], h[o], U


def half(k, b11=B11):
    return _grid(os.path.join(b11, "lattice_k_in_half_part*.npz"), k)


def off(k, b11=B11):
    s = phi = h = U = Lu = None
    for p in _parts(os.path.join(b11, "lattice_k_in_off_part*.npz")):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((len(DIRS), s.size, phi.size, h.size, N_REG + k), np.nan)
            Lu = np.full((len(DIRS), s.size, phi.size, h.size), np.nan)
        c = np.concatenate([d["creg"], d["cext"]], axis=1)[:, cols(k)]
        for (dd, i, j, kk), u, L in zip(d["idx"], c, d["L_used"]):
            U[dd, i, j, kk] = u
            Lu[dd, i, j, kk] = L
    if not np.all(np.isfinite(U)):
        raise SystemExit("incomplete offset lattice")
    return ({o: (s, phi, h, U[q]) for q, o in enumerate(DIRS)},
            {o: Lu[q] for q, o in enumerate(DIRS)})


def family_in_coefs(k, which="both"):
    """Coefficients (setting) of the training and held-out members "in"
    (``stageB/b8_g214/family_in_part00of01.npz``) on the 26 registered vectors
    and the first k extra modes: (Ut, Uh, tr, ho)."""
    import family_b as FB
    import g2_7

    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(SB, "b3", "basis.npz"))
    E = np.stack([np.load(os.path.join(SB, "b9_in", f"extra_{m:02d}.npz"))["vector"]
                  for m in range(1, k + 1)]) if k else np.zeros((0, 1))
    Bm = bz["basis"][:N_REG] if not k else np.concatenate([bz["basis"][:N_REG], E])
    offv = FB.vec(bz["f0"], W1, b0) - FB.vec(bz["f00"], W1, b0)
    tr, ho = FB.used_lists()
    d = np.load(os.path.join(SB, "b8_g214", "family_in_part00of01.npz"))
    Ut = np.full((len(tr), Bm.shape[0]), np.nan)
    Uh = np.full((len(ho), Bm.shape[0]), np.nan)
    for f, kd, i in zip(d["F"], d["kind"], d["index"]):
        u = Bm @ (FB.vec(f, W1, b0) + offv)
        (Ut if str(kd) == "t" else Uh)[int(i)] = u
    if not (np.all(np.isfinite(Ut)) and np.all(np.isfinite(Uh))):
        raise SystemExit("the family 'in' is incomplete")
    return Ut, Uh, tr, ho
