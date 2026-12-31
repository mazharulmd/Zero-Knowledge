"""
Paired stealth test of the v2 attack construction (src/grid_datasets_v2.py) against src/state_estimation.py.

Each frame is tested twice with the *same* meter noise: untouched, and with the attack added. A stealthy attack must
not raise the flag rate. Controls: the model must match pandapower, a gross meter error must be caught, zero-injection
buses must stay at zero, and an inconsistent attack (same bus meters changed, branch-flow meters left alone) must be
caught, so the test can fail. Exits non-zero if any of these does not hold.

"10% model error" is reported for information only: an attacker whose admittances are all 10% off. It was first tried
as the control and was not caught, because the inconsistency it leaves is below meter noise.

  python audit/stealth_check_v2.py [frames per grid, default 150]
"""
import os, subprocess, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def check(case, n):
    import numpy as np, pandapower.networks as pn
    import grid_datasets_v2 as g
    from state_estimation import ACModel, neighbours
    net = getattr(pn, case)(); m = ACModel(net); rng = np.random.default_rng(7)
    vm, va = net.res_bus.vm_pu.values, np.deg2rad(net.res_bus.va_degree.values)
    z0 = m.split(m.h(vm, va) * m.base); r = net.res_line
    err = max(np.abs(z0[4][:m.nl] - r.p_from_mw).max(), np.abs(z0[6][:m.nl] - r.p_to_mw).max(), np.abs(z0[5][:m.nl] - r.q_from_mvar).max())
    if len(net.trafo):
        err = max(err, np.abs(z0[4][m.nl:] - net.res_trafo.p_hv_mw).max())
    S = np.hypot(*m.split(m.h(vm, va))[2:4])
    pos = {int(b): i for i, b in enumerate(net.bus.index)}
    loads = {pos[int(b)] for b in net.load.bus}; gens = {pos[int(b)] for b in [*net.gen.bus, *net.ext_grid.bus]}
    zero = np.array(sorted(set(range(m.N)) - loads - gens), dtype=int); pool = np.array(sorted(loads - gens))
    wrong = object.__new__(ACModel); wrong.__dict__.update(m.__dict__)
    wrong.Y, wrong.Yf, wrong.Yt = 0.9 * m.Y, 0.9 * m.Yf, 0.9 * m.Yt
    F = {k: [] for k in ("untouched", "attacked", "inconsistent", "10% model error", "gross error")}; leak = 0.0
    for _ in range(n):
        k = int(rng.integers(max(2, m.N // 12), max(4, m.N // 5))); c = [int(rng.choice(pool))]
        while len(c) < k:
            reach = np.array(c)
            for _ in range(3):
                reach = np.union1d(reach, np.intersect1d(neighbours(m, reach), zero))
            near = np.intersect1d(neighbours(m, reach), np.setdiff1d(pool, c))
            if not len(near):
                break
            c.append(int(rng.choice(near)))
        dva, dvm, s = np.zeros(m.N), np.zeros(m.N), rng.choice([-1, 1])
        dva[c], dvm[c] = s * rng.uniform(0.7, 1.3, len(c)) * 0.03, s * rng.uniform(0, 0.5, len(c)) * 0.03
        v2, a2, *_ = g.shift_within_budget(m, vm, va, dvm, dva, zero, float(np.median(S[S > 1e-6])), rng.uniform(*g.BUDGET))
        e = rng.normal(size=len(m.sigma)) * m.sigma
        z = m.h(vm, va) + e
        inj = m.split(m.h(v2, a2))
        if len(zero):
            leak = max(leak, m.base * np.abs(np.r_[inj[2][zero], inj[3][zero]]).max())
        gross = z.copy(); gross[2 * m.N + rng.integers(m.N)] += 15 * m.sigma[2 * m.N]
        lazy = m.h(v2, a2) - m.h(vm, va); lazy[4 * m.N:] = 0.0
        for key, x in (("inconsistent", z + lazy), ("untouched", z), ("attacked", m.h(v2, a2) + e), ("10% model error", z + wrong.h(v2, a2) - wrong.h(vm, va)), ("gross error", gross)):
            F[key].append(m.bad_data(x))
    P = {k: 100 * np.mean(v, axis=0) for k, v in F.items()}
    changed = int(np.sum(np.any(np.array(F["untouched"]) != np.array(F["attacked"]), axis=1)))
    print(f"{case:8s} n={n} model error {err:.0e} MW, zero-injection leak {leak:.0e} MW | flagged chi2/LNR %: "
          + ", ".join(f"{k} {v[0]:.1f}/{v[1]:.1f}" for k, v in P.items()) + f" | verdict changed by the attack in {changed} frames", flush=True)
    ok = err < 1e-3 and leak < 1e-3 and P["gross error"].max() > 60 and np.all(P["attacked"] <= P["untouched"] + 3) and P["inconsistent"].max() > P["attacked"].max() + 20
    sys.exit(0 if ok else f"{case}: a condition failed")


if __name__ == "__main__":
    n = sys.argv[-1] if sys.argv[-1].isdigit() else "150"
    if len(sys.argv) == 3:
        check(sys.argv[1], int(n))
    P = [subprocess.Popen([sys.executable, __file__, c, n]) for c in ("case14", "case30", "case39", "case118")]
    sys.exit(any([p.wait() for p in P]))
