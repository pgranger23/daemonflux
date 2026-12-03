"""Node-local cells with a coefficient given as a function (stage B, order Q;
``stageB/PHASE_B4_PLAN.md``).

The assembly of ``assemble_local.iaz_parts`` with three openings, all off by
default:

- ``ucoef(l, s, phi)``: the coefficients (>= n_vec) of layer l at the reduced
  displacement s and the azimuth phi (default: the lattice, ``assemble_local.
  interp_u`` at the layer's altitude);
- ``hl``: the altitudes of the layers (default ``assemble_local.layer_mids``); used
  for s and for the lattice (h_max: the layers above take a lower altitude);
- ``branches``: two coefficient functions (in, out) applied to the two branches of
  the stored response separately (G2.14), instead of one to their sum.

With the defaults the result is ``assemble_local.iaz_parts`` bit for bit (test).
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "gates"))

import assemble_local as AL  # noqa: E402
import layers as LY  # noqa: E402


def lattice_coef(lat, hl):
    """ucoef of a lattice at the altitudes hl (exact lattice nodes)."""
    def u(l, s, phi):
        return AL.interp_u(lat, s, phi, hl[l])
    return u


def lattice_coef_h(lat):
    """u(h, s, phi) of a lattice at any altitude in its range: linear in h between
    the lattice altitudes (exact at a node)."""
    hh = lat[2]

    def u(h, s, phi):
        k = int(np.argmin(np.abs(hh - h)))
        if abs(hh[k] - h) <= 1e-6:
            return AL.interp_u(lat, s, phi, hh[k])
        j = int(np.clip(np.searchsorted(hh, h) - 1, 0, hh.size - 2))
        t = (h - hh[j]) / (hh[j + 1] - hh[j])
        return ((1 - t) * AL.interp_u(lat, s, phi, hh[j])
                + t * AL.interp_u(lat, s, phi, hh[j + 1]))
    return u


def by_branch(dIL, which):
    """(K = n_fine * 2, ...) -> (n_layers, 2, ...), the branches kept."""
    nf = len(LY.FINE_KM) - 1
    x = dIL.reshape((nf, LY.N_BRANCH) + dIL.shape[1:])
    if which == "fine":
        return x
    cof = LY.coarse_of_fine()
    out = np.zeros((len(LY.COARSE_KM) - 1,) + x.shape[1:])
    for i, c in enumerate(cof):
        out[c] += x[i]
    return out


def iaz_parts(I0, mu0, solves, n_vec, which="coarse", ucoef=None, hl=None,
              lat=None, branches=None, n_q=16, az_edges=None):
    """As ``assemble_local.iaz_parts``: (I0 table, contributions (n_vec, nb, ...)).

    Parameters
    ----------
    ucoef : callable (l, s, phi) -> coefficients; default the lattice ``lat``.
    hl : altitudes of the layers [km]; default ``assemble_local.layer_mids``.
    branches : None or (ucoef_in, ucoef_out), each as ``ucoef``.
    """
    import assemble3d as A3
    import family_b as FB

    az_edges = np.asarray(A3.AZ_EDGES if az_edges is None else az_edges, float)
    hl = list(AL.layer_mids(which) if hl is None else hl)
    if len(hl) != len(AL.layer_mids(which)):
        raise ValueError("one altitude per layer")
    if ucoef is None and branches is None:
        ucoef = lattice_coef(lat, hl)
    use = sorted([sv for sv in solves if sv[0] < n_vec], key=lambda t: t[0])
    if len(use) != n_vec or [sv[0] for sv in use] != list(range(n_vec)):
        raise SystemExit(f"vectors 0..{n_vec - 1} asked, {len(use)} solved")
    tl = use[0][2]
    if any(sv[2] != tl for sv in use):
        raise SystemExit("the solves have different tangent lists")
    scale = np.array([sv[1] for sv in use])
    if branches is None:
        A = np.stack([AL.fine_to_layers(sv[3], which) for sv in use])
        funcs = [ucoef]
    else:
        Ab = np.stack([by_branch(sv[3], which) for sv in use])   # (j,l,b,t,...)
        funcs = list(branches)
    amax = {h: FB.alpha_of_c(0.0, h) for h in set(hl)}
    S = np.array([[FB.alpha_of_c(m0, h) / amax[h] if amax[h] > 0 else 0.0
                   for m0 in mu0] for h in hl])
    xg, wg = np.polynomial.legendre.leggauss(n_q)
    nb = az_edges.size - 1
    base = np.broadcast_to(np.asarray(I0, float), (nb,) + np.shape(I0)).copy()
    parts = np.zeros((n_vec, nb) + np.shape(I0))
    for b in range(nb):
        a0, a1 = az_edges[b], az_edges[b + 1]
        phis = 0.5 * (a1 - a0) * xg + 0.5 * (a0 + a1)
        for phi_q, w_q in zip(phis, wg):
            ph = np.radians(phi_q)
            trig = np.array([np.cos(m * ph) if p == "c" else np.sin(m * ph)
                             for m, p in tl])
            for ib, f in enumerate(funcs):
                Aq = A if branches is None else Ab[:, :, ib]
                G = np.tensordot(trig, Aq, axes=(0, 2))          # (j, l, e, k, i)
                Uq = np.array([[f(l, S[l, i], phi_q)[:n_vec]
                                for i in range(len(mu0))]
                               for l in range(len(hl))])         # (l, i, j)
                parts[:, b] += 0.5 * w_q * np.einsum("lij,jleki->jeki",
                                                     Uq / scale[None, None], G)
    return base, parts


def cells(I0, mu0, solves, ks, n_vec, **kw):
    base, parts = iaz_parts(I0, mu0, solves, n_vec, **kw)
    return AL.cells_from(mu0, base + parts.sum(axis=0), ks)
