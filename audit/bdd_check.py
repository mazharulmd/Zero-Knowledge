"""Do the repo's "stealthy" FDIAs evade a real AC state estimator with a chi-square bad-data test?

src/grid_datasets.py never runs a state estimator: its `evaded` flag only sums the attacker's small admittance
error. This script fits weighted least squares to noisy AC measurements (V, theta, P/Q injections, P/Q at both
line ends, same noise levels as the dataset) and applies the 95% chi-square test to the residual.

Controls, all of which must behave or the script exits non-zero:
  model   h(x) must reproduce pandapower's own line flows and injections
  clean   unattacked measurements must be flagged about 5% of the time
  exact   a mathematically stealthy attack a = h(x+c) - h(x) must also be flagged about 5% of the time
  gross   a 15-sigma error on one bus-injection meter must usually be flagged

  python audit/bdd_check.py            # case39, case30, case118 in parallel
"""
import os, subprocess, sys, warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
CASES = (("case39", 1, 100), ("case30", 2, 100), ("case118", 3, 50))


def check(case, seed, n):
    import numpy as np, pandapower as pp, pandapower.networks as nw, grid_datasets as gd
    from scipy.stats import chi2
    rng, net = np.random.default_rng(seed), getattr(nw, case)()
    pp.runpp(net, numba=False, calculate_voltage_angles=True)
    adj, base, nl, N = gd._build_adjacency(net), net.sn_mva, len(net.line), len(net.bus)
    I = net._ppc["internal"]
    lo, hi = net._pd2ppc_lookups["branch"]["line"]
    Y, Yf, Yt = I["Ybus"].toarray(), I["Yf"].toarray()[lo:hi], I["Yt"].toarray()[lo:hi]
    f, t = I["branch"][lo:hi, 0].real.astype(int), I["branch"][lo:hi, 1].real.astype(int)
    pos = np.array([net._pd2ppc_lookups["bus"][b] for b in net.bus.index])
    if sorted(pos) != list(range(Y.shape[0])):
        sys.exit(f"{case}: bus mapping is not one-to-one")
    inv = np.argsort(pos)

    def h(vm, va):
        V = vm * np.exp(1j * va)
        S, Sf, St = V * np.conj(Y @ V), V[f] * np.conj(Yf @ V), V[t] * np.conj(Yt @ V)
        return np.r_[vm, va, S.real, S.imag, Sf.real, Sf.imag, St.real, St.imag]

    def jac(vm, va):
        V = vm * np.exp(1j * va); E = V / vm
        rows = [np.eye(2 * N)]
        for M, i in ((Y, np.arange(N)), (Yf, f), (Yt, t)):
            C = np.zeros((len(i), N)); C[np.arange(len(i)), i] = 1
            cur, Vi = np.conj(M @ V)[:, None], V[i][:, None]
            dva, dvm = 1j * (cur * (C * V) - Vi * np.conj(M * V)), Vi * np.conj(M * E) + cur * (C * E)
            rows += [np.c_[dvm.real, dva.real], np.c_[dvm.imag, dva.imag]]
        return np.vstack(rows)

    r = net.res_bus
    ps, qs = max(float(np.std(r.p_mw)), 10.0), max(float(np.std(r.q_mvar)), 10.0)
    flow = [np.full(nl, 0.022 * x / base) for x in (ps, qs, ps, qs)]
    sig = np.r_[np.full(N, 0.0055), np.full(N, 0.0075), np.full(N, 0.022 * ps / base), np.full(N, 0.022 * qs / base), *flow]
    limit = chi2.ppf(0.95, len(sig) - 2 * N)

    def flagged(z):
        vm, va = z[:N].copy(), z[N:2 * N].copy()
        for _ in range(12):
            dx = np.linalg.lstsq(jac(vm, va) / sig[:, None], (z - h(vm, va)) / sig, rcond=None)[0]
            vm += dx[:N]; va += dx[N:]
            if np.abs(dx).max() < 1e-7:
                break
        return (((z - h(vm, va)) / sig) ** 2).sum() > limit

    z0 = h(r.vm_pu.values[inv], np.deg2rad(r.va_degree.values)[inv]) * base
    err = max(np.abs(z0[4 * N:4 * N + nl] - net.res_line.p_from_mw).max(), np.abs(z0[4 * N + 2 * nl:4 * N + 3 * nl] - net.res_line.p_to_mw).max(),
              np.abs(z0[2 * N:3 * N][pos] + r.p_mw).max())
    P, Q, Pg = net.load.p_mw.values.copy(), net.load.q_mvar.values.copy(), net.gen.p_mw.values.copy()
    out = {"clean": [], "exact": [], "gross": [], "repo": [], "claimed": []}
    while len(out["repo"]) < n:
        s = rng.uniform(0.78, 1.12)
        st = gd._run_ac_pf_state(net, P, Q, Pg, *(np.clip(s + rng.normal(0, 0.06, len(P)), 0.55, 1.25) for _ in range(2)),
                                 np.clip(s + rng.normal(0, 0.05, len(Pg)), 0.6, 1.25))
        if st is None:
            continue
        vm, va = st[0][inv], st[1][inv]
        z = h(vm, va) + rng.normal(size=len(sig)) * sig
        k = int(rng.integers(max(2, N // 12), max(4, N // 5)))
        target = rng.choice(N, k, replace=False)
        c = np.zeros(2 * N); sign = rng.choice([-1, 1], k)
        c[target], c[N + target] = sign * rng.uniform(0.008, 0.025, k), sign * rng.uniform(0.012, 0.038, k)
        out["clean"].append(flagged(z))
        out["exact"].append(flagged(z + h(vm + c[:N], va + c[N:]) - h(vm, va)))
        g = z.copy(); g[2 * N + rng.integers(N)] += 15 * sig[2 * N]; out["gross"].append(flagged(g))
        # the repo's own injection code, fed the same noisy meters (its bus powers are load-positive, in MW)
        lines = [z[4 * N + i * nl:4 * N + (i + 1) * nl] * base for i in range(4)]
        a = gd._inject_stealthy_ac_fdia(net, adj, z[:N][pos], z[N:2 * N][pos], -z[2 * N:3 * N][pos] * base, -z[3 * N:4 * N][pos] * base,
                                        *lines, target, rng, intensity=float(rng.uniform(0.85, 1.35)))
        out["repo"].append(flagged(np.r_[a[0][inv], a[1][inv], -a[2][inv] / base, -a[3][inv] / base, *(x / base for x in a[4:8])]))
        out["claimed"].append(not a[8])
    pc = {k: 100 * float(np.mean(v)) for k, v in out.items()}
    print(f"{case:8s} n={n:3d} | model error {err:.0e} MW | flagged: clean {pc['clean']:.0f}%, exact stealth {pc['exact']:.0f}%, "
          f"gross error {pc['gross']:.0f}% | REPO FDIA {pc['repo']:.0f}% (repo's own flag says {pc['claimed']:.0f}%)", flush=True)
    if err > 1e-3 or max(pc["clean"], pc["exact"]) > 15 or pc["gross"] < 50:
        sys.exit(f"{case}: a control failed, do not use these numbers")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        jobs = [subprocess.Popen([sys.executable, __file__, *map(str, c)]) for c in CASES]
        sys.exit(any([p.wait() for p in jobs]))
