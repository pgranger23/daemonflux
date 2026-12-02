"""The sink tangent split by altitude layer and branch (stage B, step B0).

``$N3/c2/solver/stageB/PHASE_B1_PLAN.md``.  For a neutrino the intensity at a chain
node is the sum of the segment sources upstream of it (no absorption: the chain scan
of the sink has T = 1 except at the breaks).  The tangent of the ground intensity in
the direction of a tangent emissivity is therefore the scan of the tangent segment
sources dQ = (d/dS) Q(S) . dS at the primal emissivity S.  Split by the layer and the
branch of each segment, dQ = sum_l dQ m_l, and the scan is linear in Q, so

    dI = sum_l scan(T, dQ m_l)          (exactly, up to rounding).

A segment belongs to the layer of the altitude of its midpoint (the mean of the
altitudes of its two nodes) and to the branch "in" (index 0: the node coordinate t of
its midpoint is negative, the particle descends towards the tangent point or the
ground) or "out" (index 1).  The layers are given by their edges in km; the last
edge may be ``inf``.

``COARSE_KM`` are the layers of the scheme, ``FINE_KM`` each of them halved (the
layer above 50 km is not split); the solves store the fine layers, so the scheme's
layers and their halving (G2.4(c2)) are both sums of stored layers.
"""

import numpy as np

COARSE_KM = (0.0, 1.0, 2.0, 4.0, 6.0, 10.0, 14.0, 20.0, 26.0, 34.0, 42.0, 50.0,
             np.inf)
FINE_KM = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0,
           17.0, 20.0, 23.0, 26.0, 30.0, 34.0, 38.0, 42.0, 46.0, 50.0, np.inf)
N_BRANCH = 2


def coarse_of_fine(fine=FINE_KM, coarse=COARSE_KM):
    """Index of the coarse layer of each fine layer (every coarse edge must be a
    fine edge)."""
    fine = np.asarray(fine, float)
    coarse = np.asarray(coarse, float)
    for e in coarse:
        if not np.any(fine == e):
            raise ValueError(f"coarse edge {e} is not a fine edge")
    mid = np.where(np.isfinite(fine[1:]), 0.5 * (fine[:-1] + fine[1:]),
                   fine[:-1] + 1.0)
    return np.searchsorted(coarse, mid, side="right") - 1


def segment_labels(rays, edges_km=FINE_KM):
    """(layer (Ns + 1,), branch (Ns + 1,)) of every segment of ``rays``; the pad
    segment Ns gets layer -1."""
    a, b = rays.seg_a, rays.seg_b
    hmid = 0.5 * (rays.node_h[a] + rays.node_h[b]) / 1e5
    edges = np.asarray(edges_km, float)
    lay = np.searchsorted(edges, hmid, side="right") - 1
    lay = np.clip(lay, 0, edges.size - 2)
    br = np.where(rays.node_t[a] + rays.node_t[b] < 0.0, 0, 1)
    return (np.concatenate([lay, [-1]]).astype(np.int64),
            np.concatenate([br, [0]]).astype(np.int64))


def masks(rays, edges_km=FINE_KM):
    """Masks (n_layers * N_BRANCH, Ns + 1), index l * N_BRANCH + branch."""
    lay, br = segment_labels(rays, edges_km)
    nl = len(edges_km) - 1
    m = np.zeros((nl * N_BRANCH, lay.size))
    ok = lay >= 0
    m[(lay * N_BRANCH + br)[ok], np.flatnonzero(ok)] = 1.0
    return m


def sink_tangent_layered(solver, emis, d_emis, mask, nodes, chunk=48):
    """The layered tangent of the ground intensity at ``nodes``.

    Parameters
    ----------
    solver : solver3d.ModeSolver (``ts.sv``)
    emis : (nE, nSk, N) primal emissivity
    d_emis : (B, nE, nSk, N) tangent emissivities
    mask : (K, Ns + 1) segment masks (:func:`masks`)
    nodes : (n,) node indices of the output

    Returns ``dI_layers`` (K, B, nE, nSk, n).
    """
    import jax
    import jax.numpy as jnp

    emis = jnp.asarray(emis)
    d_emis = jnp.asarray(d_emis)
    nE, nSk, N = emis.shape
    B = d_emis.shape[0]
    flat = jnp.reshape(emis, (nE * nSk, N))
    dflat = jnp.reshape(d_emis, (B, nE * nSk, N))
    z = jnp.zeros(chunk)
    T, c = solver._seg_weights(z, z)
    M = jnp.asarray(mask)
    nod = jnp.asarray(np.asarray(nodes, np.int64))

    @jax.jit
    def per_chunk(Sv, dS):
        def src(S):
            return solver._seg_source(S, c)

        dQ = jax.vmap(lambda d: jax.jvp(src, (Sv,), (d,))[1])(dS)  # (B, h, Ns+1)

        def scan_one(q):
            return solver._chain_scan(T, q, jnp.zeros(q.shape[0]))[:, nod]

        def one_mask(m):
            return jax.vmap(scan_one)(dQ * m[None, None, :])           # (B, h, n)

        return jax.lax.map(one_mask, M)                               # (K, B, h, n)

    parts = []
    for i in range(0, flat.shape[0], chunk):
        blk = flat[i:i + chunk]
        dblk = dflat[:, i:i + chunk]
        n = blk.shape[0]
        if n < chunk:
            blk = jnp.concatenate([blk, jnp.zeros((chunk - n, N))], axis=0)
            dblk = jnp.concatenate([dblk, jnp.zeros((B, chunk - n, N))], axis=1)
        parts.append(np.asarray(per_chunk(blk, dblk))[:, :, :n])
    out = np.concatenate(parts, axis=2)                                # (K,B,nE*nSk,n)
    return out.reshape(mask.shape[0], B, nE, nSk, len(nodes))


def run_tangents_layered(ts, tangents, batch, mask, log=print):
    """``assemble3d.run_tangents`` (no ``top_c``: the frozen primal) with, per batch,
    the layered tangent of the ground intensity (key ``dI_layers`` (K, n, nE, nSk,
    n_mu0)).  Every other key is computed by the same calls as ``run_tangents``."""
    import solver3d as S3

    nodes, mu0 = S3.ground_table_nodes(ts.rays)
    res = {"mu0": mu0, "tangents": [], "dI": [], "dF_ground": [], "d_res": [],
           "d_up_res": [], "timing": [], "dI_layers": []}
    import time
    for i in range(0, len(tangents), batch):
        part = tangents[i:i + batch]
        out = ts.solve(np.stack([t[2] for t in part]), [t[0] for t in part])
        I, dI = S3.sink_tangent(ts.sv, out["emis"], out["d_emis"])
        res["I"] = np.asarray(I)[:, :, nodes]
        res["F_ground"] = np.asarray(out["F_ground"])
        res["res"] = np.asarray(out["res"])
        res["up_res"] = np.asarray(out["up_res"])
        res["dI"].append(np.asarray(dI)[:, :, :, nodes])
        res["dF_ground"].append(np.asarray(out["d_F_ground"]))
        res["d_res"].append(np.asarray(out["d_res"]))
        res["d_up_res"].append(np.asarray(out["d_up_res"]))
        t0 = time.process_time()
        res["dI_layers"].append(sink_tangent_layered(ts.sv, out["emis"],
                                                     out["d_emis"], mask, nodes))
        tim = dict(out["timing"], batch=len(part),
                   layered_cpu_s=time.process_time() - t0)
        res["tangents"] += [(t[0], t[1]) for t in part]
        res["timing"].append(tim)
        log(f"batch {i // batch}: orders {[(t[0], t[1]) for t in part]}, "
            f"{out['timing']['cpu_s'] / 60:.1f} core-min, layered "
            f"{tim['layered_cpu_s'] / 60:.1f} core-min")
    for k in ("dI", "dF_ground", "d_res", "d_up_res"):
        res[k] = np.concatenate(res[k], axis=0)
    res["dI_layers"] = np.concatenate(res["dI_layers"], axis=1)
    return res
