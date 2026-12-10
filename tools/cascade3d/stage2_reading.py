"""The reading of the term (A) in the cells (G2.16, "What is built"; reading a1):
sum over layers l, vectors j and components c of d_c u_j(node of layer l) x
H_{j,c,l}(cell), beside the product of stage 1.  ``assemble_coef.py`` and
``lattice_interp.py`` are used as they are.

H of a vector and a component is held at the three radii of the reading b2 (H_k,
k = 0, 1, 2, each split by fine layer and branch as the tangents of stage 1); the
term takes sum_k w_k(h_l) H_{k,l}.  The coefficient gradient d_c u_j at a node is
read from the offset lattice "in" (``lattice_in.off``): (u_{c+} - u_{c-}) / 2L,
L = 25 km, in the scheme's reading of the lattice, per cm (H is a field times a
length in cm).  The solve of vector j carries its scale: the gradient is divided by
it, as ``assemble_coef.iaz_parts`` divides the coefficients.
"""

import numpy as np

L_OFF_CM = 25.0e5
PAIRS = {"E": ("E", "W"), "N": ("N", "S")}


def gradient_lattice(lats, comp, j):
    """(s, phi, h, dU) with dU (ns, nphi, nh, 1): d_comp u_j per cm on the offset
    lattice's nodes."""
    a, b = PAIRS[comp]
    s, phi, h, Ua = lats[a]
    Ub = lats[b][3]
    d = (Ua[..., j] - Ub[..., j]) / (2.0 * L_OFF_CM)
    return s, phi, h, d[..., None]


def term_parts(I0, mu0, H_by_radius, grad_lat, scale, which="coarse", reading=
               "catmull_rom", radii_km=None):
    """The term's contribution table (nb, ...) of one vector and one component.

    ``H_by_radius``: [(tangent list, dIL (K, n_t, nE, nSk, n_mu0))] for k = 0, 1, 2;
    ``grad_lat``: :func:`gradient_lattice`; ``scale``: the vector's solve scale."""
    import assemble_coef as AC
    import assemble_local as AL
    import lattice_interp as LI
    import stage2_term as T2

    radii_km = T2.RADII_KM if radii_km is None else radii_km
    import layers as LY

    hl = list(AL.layer_mids(which))
    hc = list(AL.layer_mids("coarse"))
    g = LI.coef(grad_lat, hc, reading)
    # a fine layer takes the gradient of the node of its coarse layer (the offset
    # lattice holds the coarse altitudes only); the radius weights use its own mid
    cmap = (list(range(len(hc))) if which == "coarse"
            else [int(c) for c in LY.coarse_of_fine()])
    W = np.array([T2.radius_weights(h, radii_km) for h in hl])     # (nl, 3)

    def ucoef(l, s, phi):
        return W[l] * float(g(cmap[l], s, phi)[0]) / scale

    solves = [(k, 1.0, tl, dIL) for k, (tl, dIL) in enumerate(H_by_radius)]
    _base, parts = AC.iaz_parts(I0, mu0, solves, len(solves), which,
                                ucoef=ucoef)
    return parts.sum(axis=0)


def term_cells(I0, mu0, stage1_table, term_table, ks):
    """|Delta K| / K of the term in the cells: (cells with the term) / (cells of
    stage 1) - 1."""
    import assemble_local as AL

    a = AL.cells_from(mu0, stage1_table + term_table, ks)
    b = AL.cells_from(mu0, stage1_table, ks)
    return a / b - 1.0
