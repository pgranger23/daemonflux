"""The toy of stage 2 for the code gate G2.15(a1) (order T, T2;
``stageA/GATES_STAGE_A_1y.md``; design ``stageB/STAGE2_DESIGN_v2.md``).

Flat, the directions in the (x, z) plane (psi from the downward vertical,
Omega = (sin psi, -cos psi)), an exponential atmosphere rho(z) = rho0 exp(-z / Hs) up
to z_top.  Two species as ``kernelset.toy_cascade``: P (a hadron; interaction length
``lam_p`` in g cm^-2; enters at the top along every downward direction with the
intensity b(x_t, Omega)) and C (made by P, one per interaction, with the angular law
g delta + (1 - g) vM(kappa) in the plane; no interaction; decays with the rate
``dec_c`` per cm).  The field at the node Y = (0, h) is the intensity of C at Y per
direction.

- ``reference``: each primary reads the deficit of its own line; C at Y is the
  integral along its ray back from Y of the production by P at each point Q, with
  P(Q, Omega_P) = b(x_t(Q, Omega_P)) exp(-tau_P(Q)), x_t the crossing of the line
  with z_top.  No column.
- ``stage1``: the column with the member of Y: every P reads b(x_t(Y, Omega_P)).
- ``term_B``: form (B) of the second note: the column C field f_g with the P boundary
  ∇m (two components; ∂x m = b'(x_t) ∂x x_t, ∂z m = b'(x_t) ∂z x_t at Y), then the
  column response to the source -Omega · f_g (C only: the collided field; P carries no
  collided part here) with zero boundary.
- ``term_note1``: the first note's term: the column response to -Omega_x f_gx with
  the full field (P and C), f_gx the response to ∂x m.
- ``term_A``: term_note1 + (z_top - h) R[∂z m], R the column C response to the P
  boundary ∂z m (the lever term of form (A)).
All column fields are 1D in z, marched on a z grid of step ``dz`` along each
direction (trapezoid with the attenuation of the step); the reference uses the same
grid along its rays.
"""

import numpy as np


class Toy:
    """Parameters and the discrete directions."""

    def __init__(self, n_dir=72, Hs=7.0, z_top=70.0, rho0=1.2e-3, lam_p=90.0,
                 dec_len_km=4.0, g=0.25, kappa=8.0, forward_only=False):
        self.n = n_dir
        self.psi = -np.pi + (np.arange(n_dir) + 0.5) * 2 * np.pi / n_dir
        self.ox, self.oz = np.sin(self.psi), -np.cos(self.psi)
        self.Hs, self.z_top, self.rho0, self.lam_p = Hs, z_top, rho0, lam_p
        self.dec = 1.0 / dec_len_km                    # 1/km
        self.down = self.oz < 0
        d = self.psi[:, None] - self.psi[None, :]      # (c, p)
        vm = np.exp(kappa * np.cos(d))
        vm /= vm.sum(axis=0, keepdims=True)
        eye = np.eye(n_dir)
        self.k = eye if forward_only else g * eye + (1 - g) * vm
        self.k = self.k * self.down[None, :]           # P only downward

    def rho(self, z):
        return self.rho0 * np.exp(-np.asarray(z) / self.Hs)

    def tau_p(self, z):
        """Optical depth of P from z_top to z along every downward direction."""
        col = (self.rho0 * self.Hs * 1e5 / self.lam_p
               * (np.exp(-np.asarray(z)[..., None] / self.Hs)
                  - np.exp(-self.z_top / self.Hs)))
        with np.errstate(divide="ignore"):
            return np.where(self.down, col / np.abs(self.oz), np.inf)

    def xt(self, x, z):
        """x where the line through (x, z) with each downward direction crosses
        z_top (upstream)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.down, np.asarray(x)[..., None]
                            + (self.z_top - np.asarray(z)[..., None])
                            * self.ox / self.oz, 0.0)


def boundary_linear(gamma):
    """b(x_t) = 1 + gamma x_t (x_t from the node's x = 0), and b'."""
    return (lambda xt: 1.0 + gamma * xt), (lambda xt: gamma + 0 * xt)


def boundary_quadratic(a, L):
    """b(x_t) = 1 + a (x_t / L) + a (x_t / L)^2, and b'."""
    return ((lambda xt: 1.0 + a * xt / L + a * (xt / L) ** 2),
            (lambda xt: a / L + 2 * a * xt / L ** 2))


def _grid(t, h, dz):
    nz = int(round(t.z_top / dz))
    return np.linspace(0.0, t.z_top, nz + 1)


def column_c(t, z, S):
    """C field in the column (z grid, directions) from the source S (z, c) per km:
    downward c marched from the top, upward c from the ground (zero inflow)."""
    F = np.zeros_like(S)
    dzs = np.diff(z)
    az = np.abs(t.oz)
    dn = np.flatnonzero((t.oz < 0) & (az > 1e-12))
    up = np.flatnonzero((t.oz > 0) & (az > 1e-12))
    for i in range(z.size - 2, -1, -1):                 # downward: from above
        ds = dzs[i] / az[dn]
        a = np.exp(-t.dec * ds)
        F[i, dn] = F[i + 1, dn] * a + 0.5 * ds * (S[i, dn] + S[i + 1, dn] * a)
    for i in range(1, z.size):                          # upward: from below
        ds = dzs[i - 1] / az[up]
        a = np.exp(-t.dec * ds)
        F[i, up] = F[i - 1, up] * a + 0.5 * ds * (S[i, up] + S[i - 1, up] * a)
    return F


def production(t, z, Pz):
    """C source per km from the P field Pz (z, p): rho / lam_p (per cm) x 1e5."""
    return (t.rho(z)[:, None] * 1e5 / t.lam_p) * (Pz @ t.k.T)


def column_p(t, z, bnd):
    """P field in the column (z, p) with the boundary values bnd (p,)."""
    return np.where(t.down, bnd[None, :] * np.exp(-t.tau_p(z)), 0.0)


def stage1(t, h, b, dz):
    z = _grid(t, h, dz)
    bY = np.where(t.down, b(t.xt(0.0, h)), 0.0)
    F = column_c(t, z, production(t, z, column_p(t, z, bY)))
    return _at(z, F, h)


def _at(z, F, h):
    i = int(np.argmin(np.abs(z - h)))
    if abs(z[i] - h) > 1e-9:
        raise ValueError("h must be a grid node")
    return F[i]


def reference(t, h, b, dz):
    """C at Y = (0, h) per direction, each primary reading its own line."""
    out = np.zeros(t.n)
    for c in range(t.n):
        az = abs(t.oz[c])
        if az < 1e-12:
            continue
        # points along the ray back from Y, on the z grid nodes
        if t.oz[c] < 0:
            zs = np.arange(h, t.z_top + 1e-9, dz)
        else:
            zs = np.arange(h, -1e-9, -dz)
        s = np.abs(zs - h) / az
        xq = -s * t.ox[c]                               # Q = Y - s Omega
        P = np.where(t.down, b(t.xt(xq, zs)) * np.exp(-t.tau_p(zs)), 0.0)
        src = (t.rho(zs) * 1e5 / t.lam_p) * (P @ t.k[c])
        f = src * np.exp(-t.dec * s)
        out[c] = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(s))
    return out


def grad_m(t, h, db):
    """∇m at Y per downward P direction: (∂x m, ∂z m) = b'(x_t) (1, -ox/oz)."""
    xt = t.xt(0.0, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = np.where(t.down, db(xt), 0.0)
        gz = np.where(t.down, -db(xt) * t.ox / t.oz, 0.0)
    return gx, gz


def terms(t, h, b, db, dz):
    """stage 1, term B (with its source), term of the first note, term A."""
    z = _grid(t, h, dz)
    gx, gz = grad_m(t, h, db)
    s1 = stage1(t, h, b, dz)
    fgx = column_c(t, z, production(t, z, column_p(t, z, gx)))
    fgz = column_c(t, z, production(t, z, column_p(t, z, gz)))
    srcB = -(t.ox[None, :] * fgx + t.oz[None, :] * fgz)
    termB = _at(z, column_c(t, z, srcB), h)
    # the first note: source -Omega_x f_gx on the full field (P and C)
    Pgx = column_p(t, z, gx)
    # H_P: L_P H_P = -ox P_gx  ->  H_P = -ox P_gx s_top(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        stop = np.where(t.down, (t.z_top - z)[:, None] / np.abs(t.oz), 0.0)
    HP = -t.ox[None, :] * Pgx * stop
    srcN = production(t, z, HP) - t.ox[None, :] * fgx
    termN = _at(z, column_c(t, z, srcN), h)
    lever = _at(z, column_c(t, z, production(t, z, column_p(t, z, gz))), h)
    termA = termN + (t.z_top - h) * lever
    return {"stage1": s1, "B": termB, "srcB_max": float(np.abs(srcB).max()),
            "note1": termN, "A": termA, "A_parts": (termN, (t.z_top - h) * lever)}


def azimuth_coupling(m=3, n_sectors=36, M=8):
    """(iv): in the solver's representation of the azimuth orders
    (``boundary.fourier_sectors`` on sector means), Omega_perp maps the order m to
    m +- 1 and Omega_z keeps m.  Returns the largest wrong coefficient and the error
    of the expected ones (cos m phi times cos phi = [cos(m-1) + cos(m+1)] / 2; times
    sin phi = [sin(m+1) - sin(m-1)] / 2; times mu (a constant in phi) keeps m)."""
    import boundary as B

    cen = np.radians(B.sector_centres(n_sectors))
    a, b = cen - np.pi / n_sectors, cen + np.pi / n_sectors

    def mean_cos(k):
        return np.where(k == 0, 1.0, (np.sin(k * b) - np.sin(k * a))
                        / np.where(k == 0, 1, k * (b - a)))

    def mean_sin(k):
        return np.where(k == 0, 0.0, (np.cos(k * a) - np.cos(k * b))
                        / np.where(k == 0, 1, k * (b - a)))
    cases = {}
    # cos(m phi) cos(phi)
    V = 0.5 * (mean_cos(m - 1) + mean_cos(m + 1))
    cases["x"] = (B.fourier_sectors(V[None], M, axis=1),
                  {("c", m - 1): 0.5, ("c", m + 1): 0.5})
    # cos(m phi) sin(phi) = [sin((m+1) phi) - sin((m-1) phi)] / 2
    V = 0.5 * (mean_sin(m + 1) - mean_sin(m - 1))
    cases["y"] = (B.fourier_sectors(V[None], M, axis=1),
                  {("s", m + 1): 0.5, ("s", m - 1): -0.5})
    # mu cos(m phi), mu = 0.37
    V = 0.37 * mean_cos(m)
    cases["z"] = (B.fourier_sectors(V[None], M, axis=1), {("c", m): 0.37})
    out = {}
    for key, ((c, s), want) in cases.items():
        got = {("c", k): float(c[0, k]) for k in range(M + 1)}
        got.update({("s", k): float(s[0, k]) for k in range(M + 1)})
        err_ok = max(abs(got[k2] - v) for k2, v in want.items())
        err_wrong = max(abs(v) for k2, v in got.items() if k2 not in want)
        out[key] = {"expected_err": err_ok, "other_orders_max": err_wrong}
    return out
