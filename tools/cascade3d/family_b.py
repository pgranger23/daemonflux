"""The family, the basis, the modes and the lattice of coefficients of stage B
(steps B0 and B3).  ``$N3/c2/solver/stageB/PHASE_B1_PLAN.md``.

- Location grid: plan A, ``LocationGrid((5, 2.5), 25)`` (5 deg x 2.5 deg over
  |x|, |y| <= 25 deg).  A node takes its table from ``sky_wide/`` if there, else
  from ``sky/``; nodes with neither (corners outside the disk of 24.76 deg) are NaN,
  and a member that reads one stops the run.
- Members: ``G2.11_family.md`` at full scale (931 training, 228 held out),
  ``family.member_many`` in forbidden-share space, 128 cap points (n_quad 8), 4
  sub-azimuths, the tables' convention for the tangent nodes; members whose moved
  point lies below the ground are left out.
- Vectors: the registered measure (``family.member_vector``) of the deficit at the
  setting, level 1 of the moments (``boundary.EnergyMoments(1).W``).
- The setting (decision 3 of 2026-12-02): the deficit of a node at (d, h) is
  v_0 + [m(d, h) - m(0, 0)], v_0 the registered cap of the site (grid B,
  ``cap_weights(10)``), m(0, 0) the family's own member at the site at h = 0.
- Basis: the first vector is v_0 / |v_0| (mode 0, carried as the cap-averaged
  forbidden shares f_0); then the POD of the training changes m - m(0, 0) with
  their part along vector 0 removed.  In forbidden-share space every
  vector is a combination of members and f_0, with its "never weight" nu (the
  deficit of a chain that never reaches the injection sphere is nu b0).
- Modes as deficits: mode 0 is the deficit of ``run_boundary`` at level 1 itself
  (bit for bit that of ``caps_G29/level1``); mode j >= 1 is the deficit at level 1
  of its forbidden shares on the chains, without clip, never-chains nu_j b0.
- Lattice: the projections u_j of members with node displacement alpha =
  s alpha(0, h) towards the azimuth phi, at altitude h, no offset, on nodes in
  (s, phi, h); step 1 (s every 0.1, phi every 15 deg) and step 2 (half of both).

Subcommands (each writes into OUT, never overwriting)::

    family OUT --part k --nparts N      members of the slice k of N
    basis OUT                           basis.npz from the family parts
    modes OUT --n 7                     inputs/mode_00..06.npz and modes.json
    lattice OUT --step 1 --part k --nparts N
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "gates"))

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
SKY = os.path.join(N3, "c2", "solver", "sky")
SKY_WIDE = os.path.join(N3, "c2", "solver", "sky_wide")
# stage B, phase 2 (stageB/PHASE_B2_PLAN.md): further draws of the tables; draw 1
# is the registered set (sky_wide/, then sky/)
DRAWS_ROOT = os.path.join(N3, "c2", "solver", "sky_draws")
B3 = os.path.join(N3, "c2", "solver", "stageB", "b3")
B4 = os.path.join(N3, "c2", "solver", "stageB", "b4")
SEED_REGISTERED = 20261123


def draw_seed(k):
    """Seed of draw k: 20261123 for the registered draw 1, 20261200 + k else."""
    return SEED_REGISTERED if int(k) == 1 else 20261200 + int(k)


def family_dir(k, b4=None):
    """Directory of the family of draw k: stageB/b3 for draw 1 (registered),
    stageB/b4/draw<k> else."""
    return B3 if int(k) == 1 else os.path.join(b4 or B4, f"draw{int(k)}")
RADIUS = 10.0
NQUAD = 8
DIRS = ("E", "W", "N", "S", "up", "down")
N_KEEP = 200            # vectors of the basis kept
N_FMODES = 61           # vectors carried to forbidden shares (mode 0 + 60)
M00 = (1.0, 0.0, 0.0, None, 0.0)   # m(0, 0): the member at the site, h = 0
H_MAX = 50.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cpu():
    t = os.times()
    return t.user + t.system


def grid_a():
    import boundary as B

    return B.LocationGrid((5.0, 2.5), 25.0)


def table_of(x, y, draw=1, root=None):
    """Path of the table of a node: for draw 1 sky_wide, else sky; for draw k >= 2
    ``<root>/d<k>/`` (root: ``DRAWS_ROOT``); None if there is none."""
    import boundary as B

    dirs = ((SKY_WIDE, SKY) if int(draw) == 1
            else (os.path.join(root or DRAWS_ROOT, f"d{int(draw)}"),))
    for d in dirs:
        p = B.table_path(d, (x, y), 0.0)
        if os.path.exists(p):
            return p
    return None


def forb_stack(grid, need=None, draw=1, root=None):
    """(n, nn, 36, nr) forbidden shares of the grid's tables; NaN where no table.
    ``draw``/``root``: the tables of that draw (``table_of``); for a draw k >= 2
    every table read must carry the seed of the draw."""
    import boundary as B

    out, paths = None, {}
    for p in range(grid.n):
        path = table_of(float(grid.x[p]), float(grid.y[p]), draw, root)
        if path is None:
            continue
        t = B.SkyTable.load(path)
        grid.check_table(t, p)
        if int(draw) != 1 and int(t.seed) != draw_seed(draw):
            raise SystemExit(f"{path}: seed {int(t.seed)}, not that of draw {draw}")
        if float(t.h_ref_km) != 0.0 or np.any(np.asarray(t.never)):
            raise SystemExit(f"{path}: h_ref or never lines")
        f = 1.0 - np.asarray(t.allowed, float)
        if out is None:
            out = np.full((grid.n,) + f.shape, np.nan)
        out[p] = f
        paths[int(p)] = path
    return out, paths


def members_full():
    """Training and held-out lists of G2.11_family.md (full scale), as written."""
    hs_tr = (0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0)
    off_tr = [(None, 0.0)] + [(d, 25.0) for d in DIRS]
    off_ho = [(None, 0.0)] + [(d, L) for L in (12.5, 25.0, 50.0) for d in DIRS]
    tr = [(c, float(p), h, o, L) for c in (0.0, 0.1, 0.3) for p in range(0, 360, 60)
          for h in hs_tr for o, L in off_tr]
    tr += [(1.0, 0.0, h, o, L) for h in hs_tr for o, L in off_tr]
    ho = [(c, float(p), h, o, L) for c in (0.05, 0.2) for p in (30, 150, 270)
          for h in (15.0, 35.0) for o, L in off_ho]
    return tr, ho


def above_ground(m):
    import boundary as B
    import family as F

    try:
        F.offset_point(B.pos_from_xy(0.0, 0.0)[0], m[2], m[1], m[0], m[3], m[4])
        return True
    except ValueError:
        return False


def used_lists():
    tr, ho = members_full()
    return [m for m in tr if above_ground(m)], [m for m in ho if above_ground(m)]


def level1_weights(ks):
    import assemble3d as A3
    import boundary as B

    _idx, b0 = A3.b0_rows(ks)
    b0 = np.asarray(b0, float)
    EM = B.EnergyMoments(ks.e_bins, ks.e_grid, b0, 1, model="GSFG:GH")
    return EM.W, b0


def vec(f, W, b0):
    """Registered vector of forbidden shares f (nn, ns, nr) at level 1."""
    import family as F

    return F.member_vector(np.einsum("ijr,xkr->ijkx", f, W), b0)


def member(m, Fst, grid, nodes):
    import family as F

    out = F.member_many(*m, Fst, grid, nodes, radius_deg=RADIUS, n_quad=NQUAD)
    if not np.all(np.isfinite(out)):
        raise SystemExit(f"member {m} reads a node without a table")
    return out


def site_cap_forb():
    """f_0: the cap of the site at h = 0 as run_boundary builds it (grid B,
    cap_weights(10)), as cap-averaged forbidden shares on the line nodes."""
    import boundary as B

    g = B.LocationGrid((5.0, 1.25), 10.0)
    W = g.cap_weights(RADIUS)
    f0 = None
    for p in np.flatnonzero(W):
        t = B.SkyTable.load(B.table_path(SKY, (g.x[p], g.y[p]), 0.0))
        g.check_table(t, p)
        x = W[p] * (1.0 - np.asarray(t.allowed, float))
        f0 = x if f0 is None else f0 + x
    return f0


def alpha_of_c(c, h):
    z = np.arccos(np.clip(c, -1, 1))
    R = 6371.0
    return np.degrees(z - np.arcsin(np.sin(z) * R / (R + h)))


def c_of_alpha(alpha, h, tol=1e-13):
    """Ground cos Z whose node at altitude h lies alpha degrees from the ground
    point (bisection; alpha in [0, alpha(0, h)])."""
    lo, hi = 0.0, 1.0                       # alpha decreases with c
    amax = alpha_of_c(0.0, h)
    if alpha >= amax:
        return 0.0
    if alpha <= 0.0:
        return 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if alpha_of_c(mid, h) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def lattice_nodes(step):
    """(s, phi, h) nodes of the lattice of the given step (1 or 2)."""
    import layers as LY

    s = np.linspace(0.0, 1.0, 10 * step + 1)
    phi = np.arange(24 * step) * (15.0 / step)
    fe = np.asarray(LY.FINE_KM, float)
    ce = np.asarray(LY.COARSE_KM, float)

    def mids(e):
        e2 = np.where(np.isfinite(e), e, H_MAX)
        m = 0.5 * (e2[:-1] + e2[1:])
        m[~np.isfinite(e[1:])] = H_MAX
        return m

    h = np.unique(np.round(np.concatenate([mids(fe), mids(ce), [0.0, 15.0]]), 9))
    return s, phi, h


# ------------------------------------------------------------- subcommands
def cmd_family(a):
    path = os.path.join(a.out, f"family_part{a.part:02d}of{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    import boundary as B

    c0 = cpu()
    tr, ho = used_lists()
    allm = [("t", i, m) for i, m in enumerate(tr)] + [("h", i, m)
                                                       for i, m in enumerate(ho)]
    mine = allm[a.part::a.nparts]
    grid = grid_a()
    Fst, paths = forb_stack(grid, draw=a.draw, root=a.root)
    nodes = B.line_nodes()
    F = np.stack([member(m, Fst, grid, nodes) for _k, _i, m in mine])
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, F=F, kind=np.array([k for k, _i, _m in mine]),
             index=np.array([i for _k, i, _m in mine]),
             members=json.dumps([m for _k, _i, m in mine]),
             tables=json.dumps(paths), cpu_s=np.asarray(cpu() - c0),
             **({} if int(a.draw) == 1 else {"draw": np.asarray(int(a.draw)),
                                               "seed": np.asarray(draw_seed(a.draw))}))
    print(f"{path}: {len(mine)} members, {cpu() - c0:.0f} core-s")


def load_family(out):
    import glob

    tr, ho = used_lists()
    Ftr = [None] * len(tr)
    Fho = [None] * len(ho)
    tabs = None
    for p in sorted(glob.glob(os.path.join(out, "family_part*.npz"))):
        d = np.load(p)
        for f, k, i in zip(d["F"], d["kind"], d["index"]):
            (Ftr if str(k) == "t" else Fho)[int(i)] = f
        t = json.loads(str(d["tables"]))
        if tabs is None:
            tabs = t
        elif t != tabs:
            raise SystemExit("the parts read different tables")
    if any(f is None for f in Ftr + Fho):
        raise SystemExit("a member is missing from the parts")
    return np.stack(Ftr), np.stack(Fho), tr, ho, tabs


def mean_family(K, b4=None):
    """The family of the mean of the draws 1 .. K: the mean of the members (a member
    is linear in the forbidden shares).  Returns (Ftr, Fho, tr, ho, tables), tables
    a list of the tables of each draw."""
    if int(K) < 1:
        raise ValueError(K)
    sF = sH = None
    tabs, tr0, ho0 = [], None, None
    for k in range(1, int(K) + 1):
        Ftr, Fho, tr, ho, t = load_family(family_dir(k, b4))
        if tr0 is None:
            tr0, ho0 = tr, ho
        elif tr != tr0 or ho != ho0:
            raise SystemExit(f"draw {k}: other members")
        sF = Ftr.copy() if sF is None else sF + Ftr
        sH = Fho.copy() if sH is None else sH + Fho
        tabs.append(t)
    return sF / K, sH / K, tr0, ho0, tabs


def m00_of_draw(k, root=None):
    """m(0, 0) on the tables of draw k (forbidden shares)."""
    import boundary as B

    grid = grid_a()
    Fst, _p = forb_stack(grid, draw=k, root=root)
    return member(M00, Fst, grid, B.line_nodes())


def build_basis(Ftr, f0, f00, W1, b0):
    """The basis of the setting (decision 3 of 2026-12-02): vector 0 = v_0 / |v_0|,
    the others the POD of the training changes m - m(0, 0) with their part along
    vector 0 removed.  Returns a dict: basis (k + 1, dim), s, fmodes and nu (the
    forbidden shares and never weights of the first vectors, linear bookkeeping),
    v0, x00, norm_v0, the carriage error."""
    X = np.stack([vec(f, W1, b0) for f in Ftr])
    v0 = vec(f0, W1, b0)
    x00 = vec(f00, W1, b0)
    n0 = float(np.linalg.norm(v0))
    e0 = v0 / n0
    dX = X - x00[None]
    cX = dX @ e0
    Xr = dX - np.outer(cX, e0)
    U, s, Vt = np.linalg.svd(Xr, full_matrices=False)
    k = min(N_KEEP - 1, Vt.shape[0])
    basis = np.vstack([e0[None], Vt[:k]])               # (k + 1, dim) orthonormal
    nf = min(N_FMODES, basis.shape[0])
    # forbidden shares of the changes with their part along vector 0 removed;
    # never weight: 1 per member, so 0 per change, and -c/|v0| from the removal
    Fr = Ftr - f00[None] - (cX / n0)[:, None, None, None] * f0[None]
    nu_r = -cX / n0
    fmodes = [f0 / n0]
    nus = [1.0 / n0]
    for j in range(nf - 1):
        w = U[:, j] / s[j]
        fmodes.append(np.tensordot(w, Fr, axes=(0, 0)))
        nus.append(float(w @ nu_r))
    fmodes = np.stack(fmodes)
    err = max(float(np.abs(vec(fmodes[j], W1, b0) - basis[j]).max())
              for j in range(nf))
    return {"basis": basis, "s": s[:k], "fmodes": fmodes, "nu": np.array(nus),
            "v0": v0, "x00": x00, "norm_v0": n0, "carriage_err": err, "X": X}


def held_residual(basis, x, n_max=200):
    """Worst entry of x - P_n x over the rows of x, for n = 0 .. n_max."""
    C = x @ basis[:n_max].T
    R = x.copy()
    w = [float(np.abs(R).max())]
    for r in range(min(n_max, basis.shape[0])):
        R -= np.outer(C[:, r], basis[r])
        w.append(float(np.abs(R).max()))
    return w


def cmd_basis(a):
    path = os.path.join(a.out, "basis.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    import boundary as B
    import g2_7

    c0 = cpu()
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = level1_weights(ks)
    Ftr, Fho, tr, ho, tabs = load_family(a.out)
    f0 = site_cap_forb()
    grid = grid_a()
    Fst, _paths = forb_stack(grid)
    f00 = member((1.0, 0.0, 0.0, None, 0.0), Fst, grid, B.line_nodes())
    bb = build_basis(Ftr, f0, f00, W1, b0)
    if bb["carriage_err"] > 1e-9:
        raise SystemExit(f"carriage of the modes: {bb['carriage_err']}")
    basis, v0, x00 = bb["basis"], bb["v0"], bb["x00"]
    Y = np.stack([vec(f, W1, b0) for f in Fho])
    xh = v0[None] + (Y - x00[None])             # held-out members in the setting
    delta = x00 - v0
    np.savez(path, basis=basis, s=bb["s"], fmodes=bb["fmodes"], nu=bb["nu"],
             norm_v0=np.asarray(bb["norm_v0"]), f0=f0, f00=f00,
             p_v0=basis @ v0, p_m00=basis @ x00,
             delta_max_entry=np.asarray(np.abs(delta).max()),
             delta_rms=np.asarray(np.sqrt(np.mean(delta ** 2))),
             held_residual_setting=np.array(held_residual(basis, xh)),
             held_residual_member=np.array(held_residual(basis, Y)),
             coef_held_setting=xh @ basis.T, coef_held_member=Y @ basis.T,
             held_vectors=Y, carriage_err=np.asarray(bb["carriage_err"]),
             members_train=json.dumps(tr), members_held=json.dumps(ho),
             tables=json.dumps(tabs), ks_sha256=ks_sha,
             cpu_s=np.asarray(cpu() - c0))
    print(f"{path}: {basis.shape[0]} vectors, carriage {bb['carriage_err']:.1e}, "
          f"delta max {np.abs(delta).max():.2e}, {cpu() - c0:.0f} core-s")


def cmd_family_mean(a):
    """The family of the mean of the draws 1 .. K as one part file in OUT
    (``family_part00of01.npz``), read by ``load_family`` and ``g2_11.py``."""
    path = os.path.join(a.out, "family_part00of01.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    c0 = cpu()
    Ftr, Fho, tr, ho, tabs = mean_family(a.draws, a.b4)
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, F=np.concatenate([Ftr, Fho]),
             kind=np.array(["t"] * len(tr) + ["h"] * len(ho)),
             index=np.concatenate([np.arange(len(tr)), np.arange(len(ho))]),
             members=json.dumps(list(tr) + list(ho)), tables=json.dumps(tabs),
             draws=np.asarray(a.draws), cpu_s=np.asarray(cpu() - c0))
    print(f"{path}: mean of {a.draws} draws, {cpu() - c0:.0f} core-s")


def cmd_basis_mean(a):
    """basis.npz of the mean of the draws 1 .. K into OUT (``stageB/b4/meanK``);
    vector 0 stays v_0 of the registered state; as ``cmd_basis`` otherwise."""
    path = os.path.join(a.out, "basis.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    import g2_7

    c0 = cpu()
    _ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = level1_weights(ks)
    Ftr, Fho, tr, ho, tabs = mean_family(a.draws, a.b4)
    f0 = site_cap_forb()
    f00 = sum(m00_of_draw(k, a.root) for k in range(1, a.draws + 1)) / a.draws
    bb = build_basis(Ftr, f0, f00, W1, b0)
    if bb["carriage_err"] > 1e-9:
        raise SystemExit(f"carriage of the modes: {bb['carriage_err']}")
    basis, v0, x00 = bb["basis"], bb["v0"], bb["x00"]
    Y = np.stack([vec(f, W1, b0) for f in Fho])
    xh = v0[None] + (Y - x00[None])
    os.makedirs(a.out, exist_ok=True)
    np.savez(path, basis=basis, s=bb["s"], fmodes=bb["fmodes"], nu=bb["nu"],
             norm_v0=np.asarray(bb["norm_v0"]), f0=f0, f00=f00,
             p_v0=basis @ v0, p_m00=basis @ x00,
             held_residual_setting=np.array(held_residual(basis, xh)),
             coef_held_setting=xh @ basis.T, held_vectors=Y,
             carriage_err=np.asarray(bb["carriage_err"]),
             members_train=json.dumps(tr), members_held=json.dumps(ho),
             tables=json.dumps(tabs), draws=np.asarray(a.draws), ks_sha256=ks_sha,
             cpu_s=np.asarray(cpu() - c0))
    print(f"{path}: mean of {a.draws} draws, {basis.shape[0]} vectors, carriage "
          f"{bb['carriage_err']:.1e}, {cpu() - c0:.0f} core-s")


def mode_deficit(fmode, nu, W1, b0, cw):
    """Deficit on the chains (Nl, 36, nE, 2) of a vector's forbidden shares, at
    level 1, no clip; never-chains nu b0."""
    D_lines = np.einsum("ijr,xkr->ijkx", fmode, W1)
    i0, i1, w0, w1, never = cw
    D = w0[:, None, None, None] * D_lines[i0] + w1[:, None, None, None] * D_lines[i1]
    D[never] = nu * np.asarray(b0, float).T[None]
    return D


def cmd_modes(a):
    import argparse as ap_
    import boundary as B
    import g2_7
    import run_solve3d as RS

    outd = os.path.join(a.out, "inputs")
    js = os.path.join(outd, "modes.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    os.makedirs(outd, exist_ok=True)
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = level1_weights(ks)
    bz = np.load(os.path.join(a.out, "basis.npz"))
    cw = B.chain_weights(ry, B.line_nodes())
    rec = {"modes": {}, "ks_sha256": ks_sha,
           "basis_sha256": sha256(os.path.join(a.out, "basis.npz"))}
    args0 = ap_.Namespace(spacing="5,1.25", half_width=10.0, shift="0,0", cap=10.0,
                          xy="0,0", sky_dir=RS.SKY_DIR, h_ref=0.0, e_sub=1,
                          e_moments=1)
    for j in range(a.n):
        p = os.path.join(outd, f"mode_{j:02d}.npz")
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
        if j == 0:
            Dc, used, where = RS.run_boundary(args0, ry, ks)
            scale = float(bz["norm_v0"])     # the solve carries |v0| e0
            # the same deficit through the forbidden shares, to rounding
            alt = mode_deficit(bz["fmodes"][0] * scale, float(bz["nu"][0]) * scale,
                               W1, b0, cw)
            chk = float(np.abs(alt - Dc).max() / np.abs(Dc).max())
        else:
            scale = 1.0
            Dc = mode_deficit(bz["fmodes"][j], float(bz["nu"][j]), W1, b0, cw)
            chk = None
        np.savez(p, Dc=Dc, vector_index=np.asarray(j), scale=np.asarray(scale))
        rec["modes"][str(j)] = {"file": p, "sha256": sha256(p), "scale": scale,
                                "rel_check_vs_forbidden_shares": chk,
                                "max_abs": float(np.abs(Dc).max())}
        print(json.dumps(rec["modes"][str(j)]), flush=True)
    with open(js, "w") as fh:
        json.dump(rec, fh, indent=1)


def cmd_lattice(a):
    path = os.path.join(a.out, f"lattice_step{a.step}_part{a.part:02d}of"
                        f"{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    import boundary as B
    import g2_7

    c0 = cpu()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = level1_weights(ks)
    bz = np.load(os.path.join(a.out, "basis.npz"))
    basis = bz["basis"][:N_FMODES]
    s, phi, h = lattice_nodes(a.step)
    pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
           for i in range(s.size)]
    mine = pts[a.part::a.nparts]
    grid = grid_a()
    Fst, _paths = forb_stack(grid)
    nodes = B.line_nodes()
    U = np.zeros((len(mine), basis.shape[0]))
    for q, (i, j, k) in enumerate(mine):
        al = s[i] * alpha_of_c(0.0, h[k])
        c = c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
        f = member((c, float(phi[j]), float(h[k]), None, 0.0), Fst, grid, nodes)
        U[q] = basis @ vec(f, W1, b0)
    np.savez(path, U=U, idx=np.array(mine), s=s, phi=phi, h=h,
             cpu_s=np.asarray(cpu() - c0))
    print(f"{path}: {len(mine)} points, {cpu() - c0:.0f} core-s")


def cmd_lattice_mean(a):
    """The lattice of the mean of the draws 1 .. K: the projections on the basis of
    ``OUT/basis.npz`` (that of the mean) of the mean of the members of each draw at
    the lattice nodes; part files as ``cmd_lattice``."""
    path = os.path.join(a.out, f"lattice_step{a.step}_part{a.part:02d}of"
                        f"{a.nparts:02d}.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    import boundary as B
    import g2_7

    c0 = cpu()
    _ry, ks, _sha = g2_7.build_geometry()
    W1, b0 = level1_weights(ks)
    bz = np.load(os.path.join(a.out, "basis.npz"))
    if int(bz["draws"]) != a.draws:
        raise SystemExit("the basis is not that of the mean of these draws")
    basis = bz["basis"][:N_FMODES]
    s, phi, h = lattice_nodes(a.step)
    pts = [(i, j, k) for k in range(h.size) for j in range(phi.size)
           for i in range(s.size)]
    mine = pts[a.part::a.nparts]
    grid = grid_a()
    nodes = B.line_nodes()
    stacks = [forb_stack(grid, draw=k, root=a.root)[0]
              for k in range(1, a.draws + 1)]
    U = np.zeros((len(mine), basis.shape[0]))
    for q, (i, j, k) in enumerate(mine):
        al = s[i] * alpha_of_c(0.0, h[k])
        c = c_of_alpha(al, h[k]) if h[k] > 0 else 1.0
        m = (c, float(phi[j]), float(h[k]), None, 0.0)
        f = sum(member(m, Fst, grid, nodes) for Fst in stacks) / a.draws
        U[q] = basis @ vec(f, W1, b0)
    np.savez(path, U=U, idx=np.array(mine), s=s, phi=phi, h=h,
             draws=np.asarray(a.draws), cpu_s=np.asarray(cpu() - c0))
    print(f"{path}: {len(mine)} points, {cpu() - c0:.0f} core-s")


def load_lattice(out, step, base="setting"):
    """The lattice of projections.  ``base="setting"``: of v_0 + [m - m(0, 0)]
    (decision 3), i.e. the stored projections of m plus basis . (v_0 - m(0, 0));
    ``"member"``: of m itself (reported beside the setting)."""
    s, phi, h, U = _load_lattice_raw(out, step)
    if base == "member":
        return s, phi, h, U
    if base != "setting":
        raise ValueError(base)
    bz = np.load(os.path.join(out, "basis.npz"))
    off = (bz["p_v0"] - bz["p_m00"])[:U.shape[-1]]
    return s, phi, h, U + off


def _load_lattice_raw(out, step):
    import glob

    s = phi = h = None
    U = None
    for p in sorted(glob.glob(os.path.join(out, f"lattice_step{step}_part*.npz"))):
        d = np.load(p)
        if U is None:
            s, phi, h = d["s"], d["phi"], d["h"]
            U = np.full((s.size, phi.size, h.size, d["U"].shape[1]), np.nan)
        for (i, j, k), u in zip(d["idx"], d["U"]):
            U[i, j, k] = u
    if U is None or not np.all(np.isfinite(U)):
        raise SystemExit(f"lattice step {step} incomplete")
    return s, phi, h, U


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("family", "basis", "modes", "lattice",
                                    "family_mean", "basis_mean", "lattice_mean"))
    ap.add_argument("out")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--draw", type=int, default=1,
                    help="family: the draw whose tables are read (1: registered)")
    ap.add_argument("--draws", type=int, default=1,
                    help="basis_mean, lattice_mean: the mean of the draws 1 .. K")
    ap.add_argument("--root", default=None, help="root of the draws (sky_draws)")
    ap.add_argument("--b4", default=None, help="stageB/b4 (families of the draws)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    {"family": cmd_family, "basis": cmd_basis, "modes": cmd_modes,
     "lattice": cmd_lattice, "family_mean": cmd_family_mean,
     "basis_mean": cmd_basis_mean,
     "lattice_mean": cmd_lattice_mean}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
