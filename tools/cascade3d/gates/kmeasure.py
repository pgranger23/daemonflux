"""The measure in units of K that needs no cap solve (stage A, phase 1b, T1).

``$N3/c2/solver/stageA/PHASE_1B_PLAN.md``, T1.  From the straight-ahead yields of
``sa_yields.py`` (chains at the cos Z of ``sa_yields.COSZ``, the 16 bins of
``sa_yields.BINS``) and the H3a group weights of the straight-ahead boundary (MCEq
grid, whole grid), a difference of forbidden shares (line node, sector, rung) is
turned into the move of K in the cells of G2.3 (species, band, row, azimuth bin):

    dK = - sum_{E in band} dE sum_{k, x} Y[c, s, E | k, x] dD_x(k)
         / sum_{E in band} dE Phi_0[c, s, E],    dD_x(k) = sum_r W_x[k, r] df_r,

with df on the chain of the row (linear in the ground zenith angle between line
nodes), its orders 0..8 averaged over the 30-deg azimuth bin.  Rows map to chains as
the plan says.  It neglects the angular spread (a cell sees its own line only), the
tangents' transport and the differences of the kernel sets.
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
YIELDS = os.path.join(N3, "c2", "solver", "stageA", "yields", "sa_yields.npz")
#: row -> chains averaged (indices into sa_yields.COSZ = .05 .15 .25 .35 .45 .65 .85)
ROW_CHAINS = ((0,), (1,), (2,), (3,), (4,), (4, 5), (5,), (5, 6), (6,), (6,))
M = 8


class KMeasure:
    def __init__(self, path=YIELDS):
        import assemble as A
        import assemble3d as A3
        import boundary as B

        self.B = B
        f = np.load(path)
        self.Y = f["Y"]                                    # (7, 4, nE, 16, 2)
        self.phi0 = f["phi0"]                              # (7, 4, nE)
        self.E = f["E"]
        self.e_bins = f["e_bins"]
        self.bins = f["bins"]
        self.cosz = f["cosz"]
        b0 = f["b0"]
        gw = B.GroupWeights(self.e_bins, model="H3A",
                            e_range=(float(self.e_bins[0]), float(self.e_bins[-1])))
        self.W = (b0[:, :, None] * gw.C)[:, self.bins]     # (2, 16, nr)
        dE = np.diff(self.e_bins)
        be = np.asarray(A.G13_BAND_EDGES)
        self.band_w = np.zeros((len(be) - 1, self.E.size))
        for b in range(len(be) - 1):
            sel = (self.E >= be[b]) & (self.E < be[b + 1])
            self.band_w[b, sel] = dE[sel]
        self.den = np.einsum("be,jse->jsb", self.band_w, self.phi0)   # (7, 4, 10)
        self.nodes = B.line_nodes()
        self.Cb, self.Sb = B.bin_mean_basis(M, A3.AZ_EDGES)           # (12, M+1)
        self.nw = [B._node_weights_one(self.nodes, True, c, 0.0) for c in self.cosz]

    def fbins(self, f_lines):
        """(7 chains, 12 azimuth bins, nr) from forbidden shares (nn, 36, nr) (or a
        stack (n, nn, 36, nr))."""
        f = np.asarray(f_lines, float)
        lead = f.shape[:-3]
        c, s = self.B.fourier_sectors(f, M, axis=-2)       # (..., nn, M+1, nr)
        out = np.zeros(lead + (len(self.cosz), self.Cb.shape[0], f.shape[-1]))
        for j, ((n0, n1), (a0, a1)) in enumerate(self.nw):
            cj = a0 * c[..., n0, :, :] + a1 * c[..., n1, :, :]
            sj = a0 * s[..., n0, :, :] + a1 * s[..., n1, :, :]
            out[..., j, :, :] = (np.einsum("am,...mr->...ar", self.Cb, cj)
                                 + np.einsum("am,...mr->...ar", self.Sb, sj))
        return out

    def dK_chains(self, fb):
        """dK (..., 4 species, 10 bands, 7 chains, 12) from fbins (..., 7, 12, nr)."""
        dD = np.einsum("...jar,xkr->...jakx", fb, self.W)   # (..., 7, 12, 16, 2)
        num = np.einsum("jsekx,...jakx->...jsae", self.Y, dD)       # (..., 7, 4, 12, E)
        nb = np.einsum("be,...jsae->...jsab", self.band_w, num)
        dK = -nb / self.den[..., :, :, None, :]
        return np.moveaxis(dK, (-4, -3, -2, -1), (-2, -4, -1, -3))

    def to_rows(self, dKc):
        """(..., 4, 10, 7, 12) -> (..., 4, 10 bands, 10 rows, 12)."""
        return np.stack([dKc[..., list(ch), :].mean(axis=-2) for ch in ROW_CHAINS],
                        axis=-2)

    def dK(self, f_lines):
        return self.to_rows(self.dK_chains(self.fbins(f_lines)))
