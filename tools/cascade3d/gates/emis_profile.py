"""Emissivity profile in altitude of the ground lines of sight (stage A, reported).

``c2/solver/stageA/GATES_STAGE_A.md``, "Emissivity profile in altitude": one C1
primal (no cutoff; geometry, kernel set and guard of the frozen cap solves,
``g2_7.build_geometry`` and ``solver3d.GUARD_PROTOTYPE``) with the emissivity kept.

For a neutrino (no absorption) the intensity at a node of a chain is the integral of
the emissivity upstream of that node along the chain.  So for the ground node g of a
line of sight (every ground line, and the horizontal node mu0 = 0 on the tangent
chain h_t = 0), the share of the line-of-sight emissivity that lies above the
altitude h of an upstream node n is exactly ``I(n) / I(g)``, with ``I`` the sink
intensity of ``assemble.sink_intensity`` (the solver's own segment rule).

Output (``OUT.npz``, never overwritten): per ground node (``mu0``), chain node
(upstream, ``h_km``), sink, energy bin the share ``share`` (float32), the bin
intensities at the ground ``I_ground``; per G13 band the band share (weight
``I_k dE_k`` of the bins whose centre lies in the band), and the check of
``I_ground`` against the primal stored in a frozen tangents file.  With ``--emis``
the emissivity itself is saved too (large; off by default).

Usage::

    taskset -c 0-3 /usr/bin/time -v -o T $PY gates/emis_profile.py OUT.npz \
        [--check $N3/c2/solver/caps_M8/cap10_B/tangents_b1.npz]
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


def cpu():
    t = os.times()
    return t.user + t.system


def upstream_shares(ry, I, nodes):
    """Per ground node: upstream chain nodes (top first), their altitudes [km] and
    ``I(n) / I(g)`` (nE, nSink, n_up).  ``I`` (nE, nSink, N)."""
    out = []
    for g in nodes:
        j = int(ry.node_line[g])
        row = ry.chain_node[j, :ry.chain_len[j]]
        p = int(np.flatnonzero(row == g)[0])
        up = row[:p + 1]
        Ig = I[:, :, g]
        sh = np.where(Ig[..., None] > 0, I[:, :, up] / np.where(
            Ig[..., None] > 0, Ig[..., None], 1.0), np.nan)
        out.append((up, ry.node_h[up] / 1e5, sh))
    return out


def band_share(sh, Ig, e_grid, e_bins, band_edges):
    """Band shares (nBand, nSink, n_up) with weights I_k dE_k of the bins whose
    centre lies in the band."""
    dE = np.diff(e_bins)
    nb = len(band_edges) - 1
    out = np.full((nb, sh.shape[1], sh.shape[2]), np.nan)
    for b in range(nb):
        k = np.flatnonzero((e_grid >= band_edges[b]) & (e_grid < band_edges[b + 1]))
        if k.size == 0:
            continue
        w = Ig[k] * dE[k, None]                                # (nk, nSink)
        out[b] = np.einsum("ks,ksn->sn", w, np.nan_to_num(sh[k])) / w.sum(0)[:, None]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--check", default="")
    ap.add_argument("--emis", action="store_true",
                    help="also save the emissivity (nE, nSink, N), float32")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; never overwritten")
    import assemble as A
    import g2_7
    import kernelset as K
    import solver3d as S3

    w0, c0 = time.time(), cpu()
    ry, ks, sha = g2_7.build_geometry()
    sv = S3.ModeSolver(ry, ks, guard=S3.GUARD_PROTOTYPE)
    w1, c1 = time.time(), cpu()
    out = sv.solve()
    emis = np.asarray(out["emis"])
    w2, c2 = time.time(), cpu()
    I = np.asarray(A.sink_intensity(sv, emis))
    w3, c3 = time.time(), cpu()
    nodes, mu0 = S3.ground_table_nodes(ry)
    sinks = [str(ks.species[i]) for i in range(ks.nS) if ks.role[i] == K.ROLE_SINK]
    prof = upstream_shares(ry, I, nodes)
    n_up = max(p[0].size for p in prof)
    nE, nSk = I.shape[0], I.shape[1]
    share = np.full((len(nodes), nE, nSk, n_up), np.nan, np.float32)
    hkm = np.full((len(nodes), n_up), np.nan)
    bands = np.full((len(nodes), len(A.G13_BAND_EDGES) - 1, nSk, n_up), np.nan)
    mono = []
    for i, (up, h, sh) in enumerate(prof):
        share[i, :, :, :up.size] = sh
        hkm[i, :up.size] = h
        bands[i, :, :, :up.size] = band_share(sh, I[:, :, nodes[i]], ks.e_grid,
                                              ks.e_bins, A.G13_BAND_EDGES)
        d = np.diff(np.nan_to_num(sh), axis=-1)
        mono.append(float(d.min()))
    Ig = I[:, :, nodes]
    chk = {}
    if a.check:
        f = np.load(a.check)
        Ic = f["I"]
        rel = np.abs(Ig - Ic) / np.maximum(np.abs(Ic), 1e-300)
        chk = {"file": a.check, "max_rel": float(rel[Ic > 0].max()),
               "bit_for_bit": bool(np.array_equal(Ig, Ic))}
    cost = {"setup_cpu_s": c1 - c0, "primal_cpu_s": c2 - c1, "sink_cpu_s": c3 - c2,
            "total_cpu_s": cpu() - c0, "wall_s": time.time() - w0,
            "peak_rss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024.0 ** 2, "affinity": sorted(os.sched_getaffinity(0)),
            "N_nodes": int(ry.N), "res_max": float(np.max(out["res"])),
            "emis_bytes_float64": int(emis.nbytes)}
    info = {"cost": cost, "check": chk, "ks_sha256": sha, "sinks": sinks,
            "monotone_min_step": float(min(mono)), "command": " ".join(sys.argv)}
    print(json.dumps(info, indent=1), flush=True)
    extra = {"emis": emis.astype(np.float32)} if a.emis else {}
    tmp = a.out + ".tmp.npz"
    np.savez_compressed(tmp, share=share, h_km=hkm, band_share=bands, mu0=mu0,
                        nodes=nodes, I_ground=Ig, e_grid=ks.e_grid, e_bins=ks.e_bins,
                        band_edges=np.asarray(A.G13_BAND_EDGES),
                        sinks=np.array(sinks), info_json=json.dumps(info), **extra)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
