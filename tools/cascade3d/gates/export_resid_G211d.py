"""Export of the residuals of G2.11d (stage A, phase 1g): inputs of the two solves.

``$N3/c2/solver/stageA/PHASE_1G_PLAN.md`` section 1.  The family of G2.11b on the
table set A0 (``g2_11b.members``, the same members and settings), rebuilt in
forbidden-share space; its basis (SVD of the registered vectors of the training
members, not centred); at r = 21 and r = 50 the held-out member whose vector
residual has the largest absolute entry; its residual carried to forbidden shares
(Δf = f_M − Σ_{j<r} (y_M·V_j) Φ_j, Φ_j = Σ_i U_ij F_i / s_j); the deficit
D = Σ_r Δf_r b0 C_r on the line nodes (no clip), on the chains of the frozen geometry
by linear interpolation (no clip), chains that never reach the injection sphere 0.

Writes ``OUT/resid_r21.npz`` and ``OUT/resid_r50.npz`` (``Dc``, the member, the
checks) and ``OUT/export.json``; refuses to overwrite.  Guard: the cost is
projected after 10 members and the run stops before ``GUARD_CORE_H``.

Usage::

    taskset -c 4 /usr/bin/time -v -o T $PY gates/export_resid_G211d.py OUT
"""

import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
G211B = os.path.join(N3, "c2", "solver", "gates", "G2.11b", "G2.11b.json")
RANKS = (21, 50)
GUARD_CORE_H = 0.25


def cpu():
    t = os.times()
    return t.user + t.system


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def lines_deficit(df, Wc2):
    """D on the line nodes (nn, ns, nE, 2) of forbidden shares (nn, ns, nr); linear,
    no clip."""
    return np.einsum("ijr,xkr->ijkx", df, Wc2)


def chains_resid(D_lines, cw):
    """Line nodes -> chains, linear, no clip; never-chains 0 (a difference of two
    deficits that are both B0 there)."""
    i0, i1, w0, w1, never = cw
    D = (w0[:, None, None, None] * D_lines[i0]
         + w1[:, None, None, None] * D_lines[i1])
    D[never] = 0.0
    return D


def residual_f(F_train, Ys, U, s, Vt, y, f, r):
    """Δf = f - sum_{j<r} (y.V_j) Phi_j and the vector residual."""
    c = Vt[:r] @ y
    Phi = np.einsum("ij,i...->j...", U[:, :r] / s[:r], F_train)
    return f - np.tensordot(c, Phi, axes=(0, 0)), y - c @ Vt[:r]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    paths = [os.path.join(out, f"resid_r{r}.npz") for r in RANKS] + [
        os.path.join(out, "export.json")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    import boundary as B
    import family as F
    import g2_11b as G
    import g2_7
    import pilot_g211 as P

    c0, w0 = cpu(), time.time()
    tr_w, ho_w = G.members()
    tr = [m for m in tr_w if G.above_ground(B, F, m)]
    ho = [m for m in ho_w if G.above_ground(B, F, m)]
    cx = P.Ctx()
    grid = B.LocationGrid((5.0, 2.5), 10.0)
    Fst = P.stack(P.forb_tables(B, grid), grid)

    def member(m):
        return F.member_many(*m, Fst, grid, cx.nodes, radius_deg=G.RADIUS,
                             n_quad=G.NQUAD)

    t = cpu()
    first = [member(m) for m in tr[:10]]
    per = (cpu() - t) / 10
    proj = (cpu() - c0 + per * (len(tr) + len(ho) - 10) + 120.0) / 3600.0
    print(f"per member {per:.3f} core-s; projected {proj:.3f} core-h (guard "
          f"{GUARD_CORE_H})", flush=True)
    if proj > GUARD_CORE_H:
        print("projection passes the guard: stop, nothing written")
        return 3
    Ftr = np.stack(first + [member(m) for m in tr[10:]])
    Fho = np.stack([member(m) for m in ho])
    if (cpu() - c0) / 3600.0 > GUARD_CORE_H:
        print("guard passed during the build: stop, nothing written")
        return 3
    X = np.stack([cx.vec(f) for f in Ftr])
    Y = np.stack([cx.vec(f) for f in Fho])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    ref = json.load(open(G211B))["curves"]["worst_R0"]
    ry, ks, ks_sha = g2_7.build_geometry()
    cw = B.chain_weights(ry, cx.nodes)
    rec = {"g2_11b_json_sha256": sha256(G211B), "n_used": [len(tr), len(ho)],
           "members_core_s": None, "ranks": {}}
    rec["members_core_s"] = cpu() - c0
    os.makedirs(out, exist_ok=True)
    for r in RANKS:
        C = Y @ Vt[:r].T
        R = Y - C @ Vt[:r]
        worst = np.abs(R).max(axis=1)
        k = int(np.argmax(worst))
        if abs(worst[k] - ref[r]) > 1e-12 * max(1.0, ref[r]):
            raise SystemExit(f"r = {r}: worst {worst[k]} != G2.11b's {ref[r]}")
        df, rv = residual_f(Ftr, Y, U, s, Vt, Y[k], Fho[k], r)
        back = cx.vec(df)
        err = float(np.abs(back - rv).max())
        if err > 1e-12 * max(1.0, float(np.abs(rv).max())) * 10:
            raise SystemExit(f"r = {r}: L(df) differs from the vector residual by "
                             f"{err}")
        D_lines = lines_deficit(df, cx.Wc2)
        Dc = chains_resid(D_lines, cw)
        info = {"r": r, "member": list(ho[k]), "member_index": k,
                "max_entry_B0": float(worst[k]), "g2_11b_worst_R0": float(ref[r]),
                "carry_check_max_abs": err,
                "Dc_max_abs": float(np.abs(Dc).max()),
                "Dc_min": float(Dc.min()), "Dc_max": float(Dc.max()),
                "never_chains": int(np.sum(cw[4])),
                "ks_sha256": ks_sha}
        p = os.path.join(out, f"resid_r{r}.npz")
        np.savez(p, Dc=Dc, D_lines=D_lines, df=df, info_json=json.dumps(info))
        info["sha256"] = sha256(p)
        rec["ranks"][str(r)] = info
        print(json.dumps(info), flush=True)
    rec["cost"] = {"core_s": cpu() - c0, "wall_s": time.time() - w0,
                   "per_member_core_s": per}
    rec["command"] = " ".join(sys.argv)
    rec["script_sha256"] = sha256(os.path.abspath(__file__))
    with open(paths[-1], "w") as fh:
        json.dump(rec, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
