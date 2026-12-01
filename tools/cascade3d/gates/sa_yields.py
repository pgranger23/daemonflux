"""Straight-ahead yields per primary bin and nucleon (stage A, phase 1b; T1-T4).

``$N3/c2/solver/stageA/PHASE_1B_PLAN.md``, "Common".  The path of G2.2 (MCEq kernel
set ``from_mceq("PHYS", loss=True)``, ``ModeSolver`` with ``GUARD_NONE``); chains at
the ground cos Z of ``COSZ``; the straight-ahead chains do not couple, so chain
copies at the same cos Z carry one bin each.

Output ``OUT.npz`` (never overwritten): ``Y`` (7 chains, 4 neutrinos, nE | 16 bins, 2
nucleons) per unit top intensity; ``phi0`` (7, 4, nE) with the full top;
``rest`` (7, 4, nE) with the top outside the 16 bins only; ``E``, ``bins``,
``cosz``, ``b0`` (2, nE).

Usage::

    taskset -c 0-3 /usr/bin/time -v -o T $PY gates/sa_yields.py OUT.npz
"""

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

COSZ = (0.05, 0.15, 0.25, 0.35, 0.45, 0.65, 0.85)
BINS = tuple(range(18, 34))
NU = ("nue", "antinue", "numu", "antinumu")


def cpu():
    t = os.times()
    return t.user + t.system


def setup(cosz):
    import grid
    import rays
    import solver3d as S3

    atm = grid.CorsikaAtmosphere()
    lev = grid.make_levels(atm)
    fam = grid.LineFamily(np.asarray(cosz, float), np.zeros(0))
    r = rays.Rays(atm, lev, fam)
    return r, S3


def ground(sv, out, r, cz):
    """(n_chains, 4, nE) neutrino ground fluxes in the order of ``cz``."""
    import assemble as A

    gf = A.ground_fluxes(sv, out)
    mu = np.asarray(gf["mu0"])
    res = np.zeros((len(cz), len(NU), np.asarray(gf[NU[0]]).shape[1]))
    for j, c in enumerate(cz):
        i = int(np.argmin(np.abs(mu - c)))
        if abs(mu[i] - c) > 1e-6:
            raise SystemExit(f"no ground node at {c}")
        for q, s in enumerate(NU):
            res[j, q] = np.asarray(gf[s])[i]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    import kernelset as K

    c0, w0 = cpu(), time.time()
    ks = K.from_mceq("PHYS", loss=True)
    names = list(ks.species)
    ip, iN = names.index("p+"), names.index("n0")
    b0 = ks.phi_top[[ip, iN]]
    nb = len(BINS)
    # chain copies: copy i of cos Z c carries bin BINS[i]; the copies are
    # separated by 1e-9 in cos Z so that the family keeps them apart
    cz = np.array([c - 1e-9 * i for c in COSZ for i in range(nb)])
    r, S3 = setup(cz)
    sv = S3.ModeSolver(r, ks, guard=S3.GUARD_NONE)
    prm = ks.params()
    Y = None
    timing = {}
    for x, isp in enumerate((ip, iN)):
        top = np.zeros(ks.phi_top.shape + (r.Nl,))
        # map each chain to its (cos Z, bin) by its impact parameter
        czc = np.sqrt(np.clip(1 - (r.line_b / r.r_e) ** 2, 0, None))
        for jl in range(r.Nl):
            m = int(np.argmin(np.abs(cz - czc[jl])))
            top[isp, BINS[m % nb], jl] = b0[x, BINS[m % nb]]
        prm["phi_top_c"] = top
        t = cpu()
        out = sv.solve(prm)
        timing[f"yield_{x}"] = cpu() - t
        g = ground(sv, out, r, cz)                       # (7 * nb, 4, nE)
        g = g.reshape(len(COSZ), nb, len(NU), -1)
        if Y is None:
            Y = np.zeros((len(COSZ), len(NU), g.shape[-1], nb, 2))
        for i, k in enumerate(BINS):
            Y[:, :, :, i, x] = g[:, i] / b0[x, k]
    r7, _S = setup(np.asarray(COSZ))
    sv7 = S3.ModeSolver(r7, ks, guard=S3.GUARD_NONE)
    full = np.broadcast_to(ks.phi_top[:, :, None], ks.phi_top.shape + (r7.Nl,)).copy()
    prm["phi_top_c"] = full
    t = cpu()
    phi0 = ground(sv7, sv7.solve(prm), r7, COSZ)
    timing["phi0"] = cpu() - t
    rest = full.copy()
    rest[ip][list(BINS)] = 0.0
    rest[iN][list(BINS)] = 0.0
    prm["phi_top_c"] = rest
    t = cpu()
    phrest = ground(sv7, sv7.solve(prm), r7, COSZ)
    timing["rest"] = cpu() - t
    recon = phrest + np.einsum("jsekx,xk->jse", Y, b0[:, list(BINS)])
    closure = float(np.max(np.abs(recon / phi0 - 1)[:, :, (ks.e_grid >= 0.1)
                                                     & (ks.e_grid <= 100)]))
    info = {"timing": timing, "cpu_s": cpu() - c0, "wall_s": time.time() - w0,
            "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024.0 ** 2, "affinity": sorted(os.sched_getaffinity(0)),
            "closure_max_rel_0p1_100GeV": closure, "command": " ".join(sys.argv)}
    print(json.dumps(info, indent=1), flush=True)
    np.savez(a.out, Y=Y, phi0=phi0, rest=phrest, E=ks.e_grid, e_bins=ks.e_bins,
             bins=np.array(BINS), cosz=np.array(COSZ), b0=b0, species=np.array(NU),
             info_json=json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
