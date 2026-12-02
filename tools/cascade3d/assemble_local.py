"""Cells of the site with the node-local attachment (stage B; plan P1).

``$N3/c2/solver/stageB/PHASE_B1_PLAN.md``.  For a ground node mu0 and an azimuth
phi of a cell,

    Phi(mu0, phi) = I0(mu0) + sum_l sum_j u_j(s(mu0, h_l), phi, h_l)
                    sum_t trig_t(phi) dI_{j, l, t}(mu0),

with dI_{j,l,t} the response of the solve of vector j, tangent t = (m, part),
restricted to the segments of layer l (both branches summed: the tables'
convention for the tangent chains), u_j read from the lattice of ``family_b.py``
(linear in s = alpha(mu0, h)/alpha(0, h), periodic linear in phi), times the
scale of the solved deficit (mode 0 carries |v0|).  The azimuth bins are averaged
by Gauss-Legendre in phi (``n_q`` per bin), then ``assemble3d.azimuth_cells``.

Layers: "coarse" (``layers.COARSE_KM``, each the sum of two stored fine layers,
the coefficient at the coarse midpoint) or "fine" (``layers.FINE_KM``).  Above
50 km the coefficient of 50 km.  ``uniform_h``: every layer takes the coefficient
of the member at that altitude (the uniform attachment at h, e.g. 15 km).
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "gates"))

import layers as LY  # noqa: E402

H_MAX = 50.0


def load_solves(dirs, tags=("b1", "b2", "b3", "b4")):
    """Per solved vector: (scale, tangents, dIL (K, n_t, nE, nSk, n_mu0)); and the
    common I0, mu0.  ``dirs``: list of (vector index, solve directory, scale)."""
    out = []
    I0 = mu0 = None
    for j, d, scale in dirs:
        tl, parts = [], []
        for t in tags:
            f = np.load(os.path.join(d, f"tangents_{t}.npz"))
            if I0 is None:
                I0, mu0 = f["I"], f["mu0"]
            elif not np.array_equal(f["I"], I0):
                raise SystemExit(f"{d}: the primal differs")
            if not np.array_equal(f["layer_edges_km"], np.asarray(LY.FINE_KM)):
                raise SystemExit(f"{d}: other layers")
            tl += [(int(m), str(p)) for m, p in zip(f["orders"], f["parts"])]
            parts.append(f["dI_layers"])
        out.append((j, float(scale), tl, np.concatenate(parts, axis=1)))
    return I0, mu0, out


def fine_to_layers(dIL, which):
    """(K = n_fine * 2 branches, ...) -> (n_layers, ...), branches summed; coarse
    layers are sums of pairs of fine layers."""
    nf = len(LY.FINE_KM) - 1
    x = dIL.reshape((nf, LY.N_BRANCH) + dIL.shape[1:]).sum(axis=1)
    if which == "fine":
        return x
    cof = LY.coarse_of_fine()
    nc = len(LY.COARSE_KM) - 1
    out = np.zeros((nc,) + x.shape[1:])
    for i, c in enumerate(cof):
        out[c] += x[i]
    return out


def layer_mids(which):
    e = np.asarray(LY.COARSE_KM if which == "coarse" else LY.FINE_KM, float)
    e2 = np.where(np.isfinite(e), e, H_MAX)
    m = 0.5 * (e2[:-1] + e2[1:])
    m[~np.isfinite(e[1:])] = H_MAX
    return m


def interp_u(lat, s_q, phi_q, h):
    """u (n_vec,) at s, phi for the lattice altitude h (exact node)."""
    s, phi, hh, U = lat
    k = int(np.argmin(np.abs(hh - h)))
    if abs(hh[k] - h) > 1e-6:
        raise SystemExit(f"altitude {h} is not a lattice node")
    i = int(np.clip(np.searchsorted(s, s_q) - 1, 0, s.size - 2))
    ts = (s_q - s[i]) / (s[i + 1] - s[i])
    dphi = phi[1] - phi[0]
    jf = (phi_q % 360.0) / dphi
    j0 = int(np.floor(jf)) % phi.size
    j1 = (j0 + 1) % phi.size
    tp = jf - np.floor(jf)
    v = ((1 - ts) * ((1 - tp) * U[i, j0, k] + tp * U[i, j1, k])
         + ts * ((1 - tp) * U[i + 1, j0, k] + tp * U[i + 1, j1, k]))
    return v


def iaz_parts(I0, mu0, solves, lat, n_vec, which="coarse", uniform_h=None,
              n_q=16, az_edges=None):
    """The azimuth-bin tables, split by vector: (I0 table (nb, nE, nSk, n_mu0),
    contributions (n_vec, nb, nE, nSk, n_mu0)).  The intensity is linear in the
    contributions; the cells (``assemble3d.azimuth_cells``, PCHIP) are not."""
    import assemble3d as A3
    import family_b as FB

    az_edges = np.asarray(A3.AZ_EDGES if az_edges is None else az_edges, float)
    hl = layer_mids(which)
    use = sorted([sv for sv in solves if sv[0] < n_vec], key=lambda t: t[0])
    if len(use) != n_vec or [sv[0] for sv in use] != list(range(n_vec)):
        raise SystemExit(f"vectors 0..{n_vec - 1} asked, {len(use)} solved")
    tl = use[0][2]
    if any(sv[2] != tl for sv in use):
        raise SystemExit("the solves have different tangent lists")
    A = np.stack([fine_to_layers(sv[3], which) for sv in use])  # (j,l,t,e,k,i)
    scale = np.array([sv[1] for sv in use])
    hu_l = [uniform_h if uniform_h is not None else h for h in hl]
    amax = {h: FB.alpha_of_c(0.0, h) for h in set(hu_l)}
    S = np.array([[FB.alpha_of_c(m0, h) / amax[h] if amax[h] > 0 else 0.0
                   for m0 in mu0] for h in hu_l])                 # (l, i)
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
            G = np.tensordot(trig, A, axes=(0, 2))          # (j, l, e, k, i)
            Uq = np.array([[interp_u(lat, S[l, i], phi_q, hu_l[l])[:n_vec]
                            for i in range(len(mu0))]
                           for l in range(len(hl))])         # (l, i, j)
            parts[:, b] += 0.5 * w_q * np.einsum("lij,jleki->jeki",
                                                 Uq / scale[None, None], G)
    return base, parts


def cells_from(mu0, table, ks):
    import assemble3d as A3

    return A3.azimuth_cells(mu0, table, ks)


def cells(I0, mu0, solves, lat, ks, n_vec, which="coarse", uniform_h=None,
          n_q=16, az_edges=None):
    """The cells (species, band, row, az) with the first ``n_vec`` vectors."""
    base, parts = iaz_parts(I0, mu0, solves, lat, n_vec, which, uniform_h, n_q,
                            az_edges)
    return cells_from(mu0, base + parts.sum(axis=0), ks)
