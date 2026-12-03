"""Order T, T1: the sizing of the attachment by branch without a solve (stage B;
``stageA/GATES_STAGE_A_1y.md``).  Writes ``stageB/b9_in/t1_sizing.json`` and the
inputs of the first extra modes ``stageB/b9_in/extra_KK.npz`` (+ ``modes.json``).

- a. Survival of the uncollided nucleon flux on the two branches of a tangent chain
  at the altitude h (the solver's atmosphere, ``g2_7.build_geometry().atm``):
  grammage from the top of the solver (the highest node) down to h on the branch
  "in", and on through the tangent point back up to h on the branch "out";
  exp(-X / 90 g cm^-2).
- b. The family "in" (``stageB/b8_g214/family_in_part00of01.npz``) in the setting,
  x = v_0 + m_in - m(0, 0); its part outside the first n registered vectors
  (n = 7, 26): the spectrum (POD of the training part), the share of the held-out
  part held and its worst entry with k extra modes; where it sits (line-node kind
  and tangent height, member altitude, azimuth order, energy).
- c. The extra modes ordered by their expected weight in the cells: the POD of the
  training part weighted per member by the emission share of its altitude
  (``stageA/emis/emis_profile.npz``, averaged over cos Z, energy and sinks).
- g. The first 10 extra modes at n = 26 in that order, carried to forbidden shares
  (the members' residuals, ``g2_11e.carry`` bookkeeping, never weights) and to
  deficits (``family_b.mode_deficit``); each checked against its vector (1e-9).

Usage::

    taskset -c 8 $PY tools/cascade3d/gates/t1_branch_sizing.py
"""

import hashlib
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
OUT = os.path.join(S, "stageB", "b9_in")
EMIS = os.path.join(S, "stageA", "emis", "emis_profile.npz")
KS = (0, 5, 10, 15, 20, 30, 40, 60, 80)
N_EXTRA = 10
LAM_N = 90.0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def labels(nn, nE, b0, M=8):
    """Label arrays (node, order, part, bin, nucleon) in the order of
    ``family.member_vector``."""
    shape = (nn, M + 1, 2, nE, 2)
    idx = np.indices(shape)
    b0t = np.asarray(b0, float).T
    ok = np.broadcast_to(b0t > 0, shape).copy()
    ok[:, 0, 1] = False
    return [i[ok] for i in idx]


def survival(atm, h_top_km):
    """exp(-X/90) on the branches in/out at h for tangent heights h_t (table)."""
    R = 6371.0
    hts = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0)
    hs = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)

    def gram(rt, r0, r1, n=4000):
        s0, s1 = np.sqrt(max(r0 ** 2 - rt ** 2, 0)), np.sqrt(max(r1 ** 2 - rt ** 2, 0))
        s = np.linspace(min(s0, s1), max(s0, s1), n)
        r = np.sqrt(rt ** 2 + s ** 2)
        rho = np.asarray(atm.density((r - R) * 1e5), float)
        return float(np.trapezoid(rho, s * 1e5))
    out = {}
    for ht in hts:
        rt = R + ht
        x_in_tp = gram(rt, rt, R + h_top_km)
        row = {}
        for h in hs:
            if h <= ht:
                continue
            x_h = gram(rt, rt, R + h)
            row[str(h)] = {"in": float(np.exp(-(x_in_tp - x_h) / LAM_N)),
                           "out": float(np.exp(-(x_in_tp + x_h) / LAM_N)),
                           "X_out_g_cm2": x_in_tp + x_h}
        out[str(ht)] = row
    return out


def emis_weight(h_members):
    d = np.load(EMIS)
    sh = np.nanmean(d["share"], axis=(1, 2))         # (58, 171)
    hk = d["h_km"]                                   # (58, 171)
    hb = np.linspace(0, 60, 61)
    w = np.zeros(hb.size - 1)
    for i in range(sh.shape[0]):
        ok = np.isfinite(hk[i]) & np.isfinite(sh[i])
        w += np.histogram(hk[i][ok], bins=hb, weights=sh[i][ok])[0]
    w /= w.sum()
    cen = 0.5 * (hb[:-1] + hb[1:])
    wd = w / np.diff(hb)                             # per km
    return np.interp(h_members, cen, wd), {"h_km": cen.tolist(), "share": w.tolist()}


def main():
    import boundary as B
    import family_b as FB
    import g2_11e as E
    import g2_7

    os.makedirs(OUT, exist_ok=True)
    js = os.path.join(OUT, "t1_sizing.json")
    if os.path.exists(js):
        raise SystemExit(f"{js} exists")
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    bz = np.load(os.path.join(B3, "basis.npz"))
    basis, fmodes, nus, f0, f00 = (bz[k] for k in ("basis", "fmodes", "nu", "f0",
                                                    "f00"))
    tr, ho = FB.used_lists()
    d = np.load(os.path.join(B8, "family_in_part00of01.npz"))
    Fin = {(str(k), int(i)): f for f, k, i in zip(d["F"], d["kind"], d["index"])}
    Ftr = np.stack([Fin[("t", i)] for i in range(len(tr))])
    Fho = np.stack([Fin[("h", i)] for i in range(len(ho))])
    Ftab, Fhtab, _t, _h, _tb = FB.load_family(B3)
    h0 = [i for i, m in enumerate(tr) if m[2] == 0.0]
    m00_same = float(np.abs(Ftr[h0] - Ftab[h0]).max())
    v0, x00 = FB.vec(f0, W1, b0), FB.vec(f00, W1, b0)
    Xt = v0 + np.stack([FB.vec(f, W1, b0) for f in Ftr]) - x00
    Xh = v0 + np.stack([FB.vec(f, W1, b0) for f in Fho]) - x00
    Xt_tab = v0 + np.stack([FB.vec(f, W1, b0) for f in Ftab]) - x00
    nodes = B.line_nodes()
    lab = labels(len(nodes["kind"]), ks.e_bins.size - 1, b0)
    kind = np.asarray(nodes["kind"])[lab[0]]
    ht = np.asarray(nodes["ht_km"], float)[lab[0]]
    order, ebin = lab[1], lab[3]
    hm_t = np.array([m[2] for m in tr])
    hm_h = np.array([m[2] for m in ho])
    res = {"m00_in_equals_table_max_abs": m00_same, "n_train": len(tr),
           "n_held": len(ho), "survival": survival(ry.atm, float(np.max(ry.node_h))
                                                  / 1e5), "outside": {}}
    w_t, wprof = emis_weight(hm_t)
    res["emission_share_by_altitude"] = wprof
    for n in (7, 26):
        Rt = Xt - (Xt @ basis[:n].T) @ basis[:n]
        Rh = Xh - (Xh @ basis[:n].T) @ basis[:n]
        Dch = Xt - Xt_tab                              # the change (training)
        share_change_in_span = float(1 - (((Dch - (Dch @ basis[:n].T)
                                              @ basis[:n]) ** 2).sum())
                                     / (Dch ** 2).sum())
        _u, s, Vt = np.linalg.svd(Rt, full_matrices=False)
        tot = float((Rh ** 2).sum())
        row = {"share_of_change_in_first_n": share_change_in_span,
               "sv_rel": (s[:81] / s[0]).tolist(),
               "held_rms_outside_per_entry": float(np.sqrt(tot / Rh.size)),
               "held_worst_outside": float(np.abs(Rh).max()), "k": {}}
        for k in KS:
            Rk = Rh - (Rh @ Vt[:k].T) @ Vt[:k] if k else Rh
            row["k"][str(k)] = {"share_held": 1 - float((Rk ** 2).sum()) / tot,
                                "worst_entry": float(np.abs(Rk).max()),
                                "rms_per_entry": float(np.sqrt((Rk ** 2).mean()))}
        e2 = (Rh ** 2).sum(axis=0)
        e2 /= e2.sum()
        where = {"tangent_nodes_share": float(e2[kind == 1].sum()),
                 "by_tangent_height": {f"{a:g}-{b:g}": float(e2[(kind == 1) & (ht >= a)
                                                                & (ht < b)].sum())
                                       for a, b in ((0, 10), (10, 20), (20, 30),
                                                    (30, 40), (40, 60))},
                 "by_order": [float(e2[order == m].sum()) for m in range(9)],
                 "by_energy_bin_top": sorted(
                     [(int(b), float(e2[ebin == b].sum())) for b in np.unique(ebin)],
                     key=lambda t: -t[1])[:8]}
        m2 = (Rh ** 2).sum(axis=1)
        where["by_member_altitude"] = {f"{h:g}": float(m2[hm_h == h].sum() / m2.sum())
                                       for h in np.unique(hm_h)}
        m2t = (Rt ** 2).sum(axis=1)
        where["by_member_altitude_train"] = {
            f"{h:g}": float(m2t[hm_t == h].sum() / m2t.sum()) for h in np.unique(hm_t)}
        row["where"] = where
        # c: weighted by the emission share of the member's altitude
        sw = np.sqrt(np.maximum(w_t, 0) + 1e-12)
        Uw, sws, Vtw = np.linalg.svd(sw[:, None] * Rt, full_matrices=False)
        row["weighted_sv_rel"] = (sws[:41] / sws[0]).tolist()
        Rk_w = Rh - (Rh @ Vtw[:N_EXTRA].T) @ Vtw[:N_EXTRA]
        row["held_share_with_10_weighted_modes"] = 1 - float((Rk_w ** 2).sum()) / tot
        res["outside"][str(n)] = row
        if n == 26:
            keep = (Uw, sws, Vtw, Rt)
    # g: the first 10 extra modes at n = 26 (weighted order)
    Uw, sws, Vtw, Rt = keep
    n = 26
    sw = np.sqrt(np.maximum(w_t, 0) + 1e-12)
    C = Xt @ basis[:n].T
    cw = B.chain_weights(ry, B.line_nodes())
    rec = {"n": n, "order": "POD of the training part outside the first 26 "
           "registered vectors, weighted per member by the emission share of its "
           "altitude", "basis_sha256": sha256(os.path.join(B3, "basis.npz")),
           "family_in_sha256": sha256(os.path.join(B8, "family_in_part00of01.npz")),
           "ks_sha256": ks_sha, "modes": {}}
    for k in range(N_EXTRA):
        a = Uw[:, k] * sw / sws[k]
        fk = np.zeros_like(f0)
        nuk = 0.0
        for m in range(len(tr)):
            if a[m] == 0:
                continue
            df, nu = E.carry(f0 + Ftr[m] - f00, 1.0, C[m], fmodes, nus)
            fk += a[m] * df
            nuk += a[m] * nu
        err = float(np.abs(FB.vec(fk, W1, b0) - Vtw[k]).max())
        if err > 1e-9:
            raise SystemExit(f"extra mode {k + 1}: carriage {err}")
        Dc = FB.mode_deficit(fk, nuk, W1, b0, cw)
        p = os.path.join(OUT, f"extra_{k + 1:02d}.npz")
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
        np.savez(p, Dc=Dc, f=fk, nu=np.asarray(nuk), vector=Vtw[k],
                 extra_index=np.asarray(k + 1), scale=np.asarray(1.0))
        os.chmod(p, 0o444)
        rec["modes"][str(k + 1)] = {"file": p, "sha256": sha256(p), "scale": 1.0,
                                    "weighted_sv_rel": float(sws[k] / sws[0]),
                                    "carry_err": err, "never_weight": nuk,
                                    "max_abs": float(np.abs(Dc).max())}
        print(json.dumps({"extra": k + 1, **rec["modes"][str(k + 1)]}), flush=True)
    with open(os.path.join(OUT, "modes.json"), "x") as fh:
        json.dump(rec, fh, indent=1)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({n: {k: res["outside"][n]["k"][k] for k in ("0", "10", "40")}
                      for n in res["outside"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
