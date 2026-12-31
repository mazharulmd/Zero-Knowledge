"""
AC measurement model, weighted-least-squares state estimation, and bad-data detection.

Used by grid_datasets_v2.py to build false data injection attacks that are stealthy by construction,
a = h(x + c) - h(x), and to *measure* how often a real detector flags them.

All arrays are in pandapower bus order. Injections are generation-positive and in per unit.
Branches are the lines followed by the transformers.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# Meter noise, same levels as the v1 benchmark: |V| in p.u., angle in rad, powers relative to the bus-power spread
SIGMA_VM, SIGMA_VA, REL_SIGMA_PQ = 0.0055, 0.0075, 0.022


class ACModel:
    """Measurement function h(x) for z = [|V|, theta, P, Q, Pf, Qf, Pt, Qt] and its estimator."""

    def __init__(self, net):
        import pandapower as pp
        pp.runpp(net, algorithm="nr", init="flat", numba=False, calculate_voltage_angles=True)
        ppc, look = net._ppc["internal"], net._pd2ppc_lookups
        pos = np.array([look["bus"][b] for b in net.bus.index])
        self.N, self.nl, self.base = len(net.bus), len(net.line), float(net.sn_mva)
        n_branch = len(net.line) + len(net.trafo)
        if ppc["Ybus"].shape[0] != self.N or sorted(pos) != list(range(self.N)) or ppc["Yf"].shape[0] != n_branch:
            raise ValueError("buses or branches do not map one-to-one onto the admittance model")
        rows = [np.arange(*look["branch"]["line"])] + ([np.arange(*look["branch"]["trafo"])] if len(net.trafo) else [])
        rows = np.concatenate(rows)
        inv = np.argsort(pos)
        self.Y = ppc["Ybus"].toarray()[np.ix_(pos, pos)]
        self.Yf, self.Yt = ppc["Yf"].toarray()[rows][:, pos], ppc["Yt"].toarray()[rows][:, pos]
        self.f, self.t = inv[ppc["branch"][rows, 0].real.astype(int)], inv[ppc["branch"][rows, 1].real.astype(int)]
        self.M = n_branch
        r = net.res_bus
        self.p_scale = max(float(np.std(r["p_mw"].values)), 10.0) / self.base
        self.q_scale = max(float(np.std(r["q_mvar"].values)), 10.0) / self.base
        sp, sq = REL_SIGMA_PQ * self.p_scale, REL_SIGMA_PQ * self.q_scale
        self.sigma = np.concatenate([
            np.full(self.N, SIGMA_VM), np.full(self.N, SIGMA_VA), np.full(self.N, sp), np.full(self.N, sq),
            np.full(self.M, sp), np.full(self.M, sq), np.full(self.M, sp), np.full(self.M, sq)])

    def without_branch(self, k: int) -> "ACModel":
        """Same grid with branch k open; its two flow meters then read zero."""
        m = object.__new__(ACModel)
        m.__dict__.update(self.__dict__)
        m.Y, m.Yf, m.Yt = self.Y.copy(), self.Yf.copy(), self.Yt.copy()
        m.Y[self.f[k]] -= self.Yf[k]
        m.Y[self.t[k]] -= self.Yt[k]
        m.Yf[k] = 0.0
        m.Yt[k] = 0.0
        return m

    def h(self, vm: np.ndarray, va: np.ndarray) -> np.ndarray:
        V = vm * np.exp(1j * va)
        S, Sf, St = V * np.conj(self.Y @ V), V[self.f] * np.conj(self.Yf @ V), V[self.t] * np.conj(self.Yt @ V)
        return np.concatenate([vm, va, S.real, S.imag, Sf.real, Sf.imag, St.real, St.imag])

    def split(self, z: np.ndarray) -> List[np.ndarray]:
        n, m = self.N, self.M
        return np.split(z, [n, 2 * n, 3 * n, 4 * n, 4 * n + m, 4 * n + 2 * m, 4 * n + 3 * m])

    def jacobian(self, vm: np.ndarray, va: np.ndarray) -> np.ndarray:
        V = vm * np.exp(1j * va)
        E = V / vm
        rows = [np.eye(2 * self.N)]
        for A, i in ((self.Y, np.arange(self.N)), (self.Yf, self.f), (self.Yt, self.t)):
            C = np.zeros((len(i), self.N))
            C[np.arange(len(i)), i] = 1.0
            cur, Vi = np.conj(A @ V)[:, None], V[i][:, None]
            dva = 1j * (cur * (C * V) - Vi * np.conj(A * V))
            dvm = Vi * np.conj(A * E) + cur * (C * E)
            rows += [np.hstack([dvm.real, dva.real]), np.hstack([dvm.imag, dva.imag])]
        return np.vstack(rows)

    def estimate(self, z: np.ndarray, max_iter: int = 15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gauss-Newton WLS. Returns (state, weighted residual, weighted Jacobian)."""
        x = z[:2 * self.N].copy()
        for _ in range(max_iter):
            H = self.jacobian(x[:self.N], x[self.N:]) / self.sigma[:, None]
            r = (z - self.h(x[:self.N], x[self.N:])) / self.sigma
            dx = np.linalg.solve(H.T @ H, H.T @ r)
            x += dx
            if np.abs(dx).max() < 1e-8:
                break
        else:
            raise RuntimeError("state estimator did not converge")
        return x, (z - self.h(x[:self.N], x[self.N:])) / self.sigma, H

    def bad_data(self, z: np.ndarray, level: float = 0.05) -> Tuple[bool, bool]:
        """(chi-square flag, largest-normalized-residual flag), each at the given family-wise false-alarm level."""
        from scipy.stats import chi2, norm
        _, r, H = self.estimate(z)
        dof = len(z) - 2 * self.N
        cov_diag = 1.0 - np.einsum("ij,ij->i", H, np.linalg.solve(H.T @ H, H.T).T)
        rn = np.abs(r) / np.sqrt(np.maximum(cov_diag, 1e-9))
        rn[cov_diag < 1e-6] = 0.0  # critical measurements have no residual to test
        return bool(r @ r > chi2.ppf(1 - level, dof)), bool(rn.max() > norm.ppf(1 - level / (2 * len(z))))

    def complete_state(self, vm: np.ndarray, va: np.ndarray, dvm: np.ndarray, dva: np.ndarray,
                       zero_inj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Falsified state for a chosen shift, keeping every zero-injection bus at exactly zero current.
        With all other voltages fixed, Y_zz V_z + Y_zo V_o = 0 determines the zero-injection voltages, so an
        operator who enforces P = Q = 0 there sees no violation.
        """
        V = (vm + dvm) * np.exp(1j * (va + dva))
        if len(zero_inj):
            o = np.setdiff1d(np.arange(self.N), zero_inj)
            V[zero_inj] = np.linalg.solve(self.Y[np.ix_(zero_inj, zero_inj)], -self.Y[np.ix_(zero_inj, o)] @ V[o])
        ang = np.angle(V)
        return np.abs(V), va + np.angle(np.exp(1j * (ang - va)))


def neighbours(model: ACModel, buses: np.ndarray, exclude: Optional[np.ndarray] = None) -> np.ndarray:
    mask = np.isin(model.f, buses) | np.isin(model.t, buses)
    out = np.setdiff1d(np.union1d(model.f[mask], model.t[mask]), buses)
    return out if exclude is None else np.setdiff1d(out, exclude)
