"""
Comprehensive 10-Seed Experimental Runner & Statistical Analysis Suite for VeriGrid-FL.

Follows strict Q1 scientific evaluation discipline:
  - 10 independent random seeds (SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909])
  - Zero test-set leakage: hyperparameter sweeps (RQ4) evaluate strictly on validation split
  - Two-sided Wilcoxon signed-rank test (alpha = 0.05) + Holm-Bonferroni correction + Cliff's delta
  - Saves all raw per-seed metrics to JSON for full auditability and plotting
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
torch.set_num_threads(1)
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

# Ensure src/ is importable by worker processes
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import grid_datasets_v2
from attacks import compute_local_update, craft_byzantine_updates, project_onto_l2_linf, project_onto_vot_predicate
from crypto_bench import run_full_crypto_benchmarks
from defenses import AggregatorState, DefenseConfig, aggregate_updates, enforces_predicate
from grid_datasets import GridBenchmark, build_or_load_all_benchmarks, partition_cross_utility_non_iid
from models import GridTempoNet, model_to_vector, vector_to_model

SEEDS_10 = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
BASE_DIR = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def evaluate_model(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    X_backdoor: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate anomaly detector on clean split + optional backdoor ASR split."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs >= 0.5).astype(np.int64)

    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    atk_f1 = float(f1_score(y, preds, pos_label=1, zero_division=0))
    prec = float(precision_score(y, preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y, preds, pos_label=1, zero_division=0))
    pr_auc = float(average_precision_score(y, probs)) if len(np.unique(y)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else 0.0
    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = float(fp / max(fp + tn, 1))

    asr = 0.0
    if X_backdoor is not None and len(X_backdoor) > 0:
        with torch.no_grad():
            bd_logits = model(torch.from_numpy(X_backdoor))
            bd_preds = bd_logits.argmax(dim=1).numpy()
            # ASR = fraction of triggered FDIA attacks misclassified as Benign (0)
            asr = float(np.mean(bd_preds == 0))

    return {
        "macro_f1": macro_f1,
        "attack_f1": atk_f1,
        "precision": prec,
        "recall": rec,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "fpr": fpr,
        "asr": asr,
        "cm": [[tn, fp], [fn, tp]],
    }


def make_defense_config(method: str, overrides: Optional[Dict[str, Any]] = None) -> DefenseConfig:
    """Create properly configured DefenseConfig for main methods and ablation variants."""
    cfg = DefenseConfig(method=method)
    if method == "VeriGrid_C1Only":
        cfg.use_c1, cfg.use_c2a, cfg.use_c2b, cfg.use_c3 = True, False, False, False
    elif method == "VeriGrid_C1C2a":
        cfg.use_c1, cfg.use_c2a, cfg.use_c2b, cfg.use_c3 = True, True, False, False
    elif method == "VeriGrid_C1C2":
        cfg.use_c1, cfg.use_c2a, cfg.use_c2b, cfg.use_c3 = True, True, True, False
    elif method == "VeriGrid_NoPhys":
        cfg.use_c1, cfg.use_c2a, cfg.use_c2b, cfg.use_c3 = True, True, True, True
        cfg.use_physics_anchor = False
    elif method == "VeriGrid_NoQuant":
        cfg.use_quantization = False
    elif method == "VeriGrid-PTP":
        cfg.client_projection = "project"
        cfg.set_radius(1.0)
    elif method == "NormClip":
        cfg.use_c2a = cfg.use_c2b = cfg.use_c3 = False
        cfg.client_projection = "clip"
        cfg.kappa_layers, cfg.kappa_global = (1e6,) * 4, 1.0  # global bound only
    if overrides:
        for k, v in overrides.items():
            if k == "radius":
                cfg.set_radius(v)
            else:
                setattr(cfg, k, v)
    return cfg


_WORKER_BENCH_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def _get_cached_benchmarks(version: str = "v1") -> Tuple[Any, Dict[str, Any]]:
    """v1: original benchmarks. v2: attacks and triggers that are stealthy by construction (grid_datasets_v2)."""
    if version not in _WORKER_BENCH_CACHE:
        loaders = {"v1": build_or_load_all_benchmarks, "v2": grid_datasets_v2.load}
        _WORKER_BENCH_CACHE[version] = loaders[version](RESULTS_DIR)
    return _WORKER_BENCH_CACHE[version]


def project_client_update(g: np.ndarray, mode: str, vot_state: Dict, prev: Optional[np.ndarray], layer_slices) -> np.ndarray:
    """What an honest utility does to its own update before committing to it and proving the rule."""
    if mode == "clip":
        return project_onto_l2_linf(g, 0.99 * vot_state["B_global"], 0.99 * vot_state["B_inf"])
    return project_onto_vot_predicate(g, vot_state, prev, layer_slices, n_iters=22)


def run_single_fl_trial(task_args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute one complete cross-utility FL training run (isolated per worker process).
    """
    bench_name = task_args["bench_name"]
    method = task_args["method"]
    attack = task_args["attack"]
    byz_frac = float(task_args["byz_frac"])
    dirichlet_alpha = float(task_args["dirichlet_alpha"])
    n_utilities = int(task_args["n_utilities"])
    n_rounds = int(task_args["n_rounds"])
    seed = int(task_args["seed"])
    eval_split = task_args.get("eval_split", "test")
    overrides = task_args.get("overrides", None)
    capture_geometry = bool(task_args.get("capture_geometry", False))

    data_version = task_args.get("data_version", "v1")
    phys_cal, benches = _get_cached_benchmarks(data_version)
    bench = benches[bench_name]

    # Deterministic non-IID cross-utility partitioning
    parts = partition_cross_utility_non_iid(
        bench.y_train, bench.bus_train, n_utilities=n_utilities,
        dirichlet_alpha=dirichlet_alpha, seed=seed + 17
    )
    utility_data = [(bench.X_train[idx], bench.y_train[idx]) for idx in parts]

    n_byz = int(round(n_utilities * byz_frac))
    rng = np.random.default_rng(seed + 1000)
    byz_indices = sorted(rng.choice(n_utilities, size=n_byz, replace=False).tolist()) if n_byz > 0 else []
    byz_set = set(byz_indices)
    honest_indices = [i for i in range(n_utilities) if i not in byz_set]
    X_triggered = None
    if data_version == "v2" and byz_indices:  # colluding utilities pool the triggered copies of their own attacks
        own = np.unique(np.concatenate([parts[i] for i in byz_indices]))
        row = np.cumsum(bench.y_train == 1) - 1
        X_triggered = bench.T_train[row[own[bench.y_train[own] == 1]]]

    # Initialize global model identically across all baselines for the same seed!
    torch.manual_seed(seed)
    global_model = GridTempoNet()
    layer_slices = global_model.get_layer_group_slices()
    d = global_model.count_parameters()

    cfg = make_defense_config(method, overrides=overrides)
    agg_state = AggregatorState(d=d, layer_slices=layer_slices, cfg=cfg)

    # Track per-round Benign False Rejection Rate (FRR) and Byzantine Acceptance Rate (BAR)
    honest_rejected_total = 0
    honest_total = 0
    byz_accepted_total = 0
    byz_total = 0
    prev_byz_grads: Dict[int, np.ndarray] = {}
    geom_snapshot: Optional[Dict[str, Any]] = None
    round_history: List[Dict[str, float]] = []

    # Split public disjoint IEEE-14 calibration benchmark into 4 fixed operational regime shards
    # (exact single-utility scale, zero private client leakage, activates C2b from Round 1!)
    n_phys = len(phys_cal.X_train)
    phys_perm = np.random.default_rng(1014).permutation(n_phys)
    phys_shards = [
        (phys_cal.X_train[idx], phys_cal.y_train[idx])
        for idx in np.array_split(phys_perm, 4)
    ]

    t_start = time.perf_counter()

    for r in range(1, n_rounds + 1):
        # 1. Compute multi-regime public Physics-Informed Calibration Gradients on disjoint IEEE-14 suite
        # Use exact class-balanced weighting on public IEEE-14 so the physics anchor v_ref/U_r has zero
        # benign-class prior bias across utilities with varying attack prevalence.
        g_phys_shards = []
        for si, (Xs, ys) in enumerate(phys_shards):
            pw_phys = float(np.clip(np.sum(ys == 0) / max(np.sum(ys == 1), 1), 1.5, 4.0))
            g_phys_shards.append(
                compute_local_update(
                    global_model, Xs, ys,
                    local_epochs=2, batch_size=128, lr=0.06, seed=seed + r * 31 + si,
                    pos_weight=pw_phys,
                )
            )
        g_phys = np.mean(g_phys_shards, axis=0).astype(np.float32)
        vot_state = agg_state.prepare_public_round_state(g_phys, g_phys_shards=g_phys_shards)

        # 2. Honest utilities compute local updates on private sub-grid telemetry
        honest_grads_map: Dict[int, np.ndarray] = {}
        for ui in honest_indices:
            X_loc, y_loc = utility_data[ui]
            honest_grads_map[ui] = compute_local_update(
                global_model, X_loc, y_loc, local_epochs=2, batch_size=128, lr=0.06,
                seed=seed + r * 101 + ui
            )

        if cfg.client_projection != "none":  # before the attack, so attackers see what is really sent
            honest_grads_map = {
                i: project_client_update(g, cfg.client_projection, vot_state, agg_state.prev_accepted_grads.get(i), layer_slices)
                for i, g in honest_grads_map.items()}

        # 3. Compromised utilities craft Byzantine / stealthy backdoor updates
        rofl_bounds = (
            float(vot_state.get("B_rofl_l2", vot_state["B_global"])),
            float(vot_state.get("B_rofl_linf", vot_state["B_inf"])),
        )
        byz_grads_map = craft_byzantine_updates(
            attack_name=attack,
            honest_updates=list(honest_grads_map.values()),
            byz_indices=byz_indices,
            global_model=global_model,
            utility_data=utility_data,
            layer_slices=layer_slices,
            round_idx=r,
            seed=seed,
            rofl_bounds=rofl_bounds,
            vot_state=vot_state,
            prev_byz_grads=prev_byz_grads,
            X_triggered=X_triggered,
        )

        all_updates: List[np.ndarray] = []
        for i in range(n_utilities):
            if i in honest_grads_map:
                all_updates.append(honest_grads_map[i])
            else:
                all_updates.append(byz_grads_map[i])

        # Capture geometric trajectory snapshot at mid-training round for qualitative analysis (Fig. 5)
        if capture_geometry and r == min(12, n_rounds - 2) and vot_state.get("U_r") is not None:
            v_ref = vot_state["v_ref"]
            U_r = vot_state["U_r"]
            pts_geom = []
            for i in range(n_utilities):
                gv = all_updates[i].astype(np.float64)
                gn = max(float(np.linalg.norm(gv)), 1e-12)
                cos_v = float(np.dot(gv, v_ref) / gn)
                sub_e = float(np.sum((U_r.T @ gv) ** 2) / (gn * gn))
                head_s, head_e = layer_slices[-1]
                head_ratio = float(np.linalg.norm(gv[head_s:head_e]) / gn)
                pts_geom.append({
                    "uid": i,
                    "is_byz": i in byz_set,
                    "cos_vref": round(cos_v, 4),
                    "subspace_energy": round(sub_e, 4),
                    "l2_norm": round(gn, 4),
                    "head_ratio": round(head_ratio, 4),
                })
            geom_snapshot = {
                "round": r,
                "tau_cos": float(vot_state["tau_cos"]),
                "gamma_sub": float(vot_state["gamma_sub"]),
                "B_global": float(vot_state["B_global"]),
                "points": pts_geom,
            }

        # 4. Run defense / aggregation
        agg_res = aggregate_updates(
            method=method,
            updates=all_updates,
            n_byz_est=max(1, n_byz) if n_byz > 0 else max(1, n_utilities // 5),
            state=agg_state,
            g_phys=g_phys,
            vot_state=vot_state,
            rng=rng,
        )

        # Update state trackers for non-VeriGrid baselines (so RoFL/ShieldFL EMA histories advance fairly!)
        if not enforces_predicate(method):
            acc_dict = {i: all_updates[i] for i in range(n_utilities) if agg_res.accepted_mask[i]}
            agg_state.update_after_round(agg_res.global_update, acc_dict)

        for bi in byz_indices:
            if agg_res.accepted_mask[bi]:
                prev_byz_grads[bi] = all_updates[bi].copy()

        # Apply global step: w^(t+1) = w^(t) + g_bar^(t) (local updates are parameter deltas w_loc - w_glob)
        w_cur = model_to_vector(global_model)
        vector_to_model(global_model, w_cur + agg_res.global_update)

        # Record rejection statistics
        for hi in honest_indices:
            honest_total += 1
            if not agg_res.accepted_mask[hi]:
                honest_rejected_total += 1
        for bi in byz_indices:
            byz_total += 1
            if agg_res.accepted_mask[bi]:
                byz_accepted_total += 1

        # Track learning curve every 4 rounds on validation set
        if r % 4 == 0 or r == n_rounds:
            val_m = evaluate_model(global_model, bench.X_val, bench.y_val)
            round_history.append({"round": r, "val_macro_f1": round(val_m["macro_f1"], 4)})

    train_wall_s = time.perf_counter() - t_start

    # Final evaluation on requested split (val for RQ4 sensitivity; test for RQ1/RQ2/RQ5)
    if eval_split == "val":
        from grid_datasets import apply_fdia_backdoor_trigger
        X_ev, y_ev = bench.X_val, bench.y_val
        pos_val = X_ev[y_ev == 1]
        X_bd_ev = bench.T_val if data_version == "v2" else (apply_fdia_backdoor_trigger(pos_val) if len(pos_val) > 0 else None)
    else:
        X_ev, y_ev, X_bd_ev = bench.X_test, bench.y_test, bench.X_backdoor_test

    final_metrics = evaluate_model(global_model, X_ev, y_ev, X_backdoor=X_bd_ev)
    final_metrics["benign_frr"] = float(honest_rejected_total / max(honest_total, 1))
    final_metrics["byz_accept_rate"] = float(byz_accepted_total / max(byz_total, 1))
    final_metrics["train_wall_s"] = round(train_wall_s, 3)

    # Optional cross-grid generalization & sensor-noise stress evaluation
    extra = {}
    if task_args.get("eval_cross_grid", False):
        target_b = "IEEE118-FDIA" if bench_name == "IEEE39-FDIA" else "IEEE39-FDIA"
        tb = benches[target_b]
        extra["cross_grid_target"] = target_b
        extra["cross_grid_metrics"] = evaluate_model(global_model, tb.X_test, tb.y_test)

        # Sensor noise stress test (2x and 4x Gaussian noise injection)
        rng_n = np.random.default_rng(seed + 555)
        for mult in [0.25, 0.50, 1.00]:
            X_noisy = (bench.X_test + rng_n.normal(0.0, mult, size=bench.X_test.shape)).astype(np.float32)
            extra[f"noise_std_{mult}"] = evaluate_model(global_model, X_noisy, bench.y_test)["macro_f1"]

    return {
        "task": {k: v for k, v in task_args.items() if k != "overrides"},
        "metrics": final_metrics,
        "round_history": round_history,
        "geom_snapshot": geom_snapshot,
        "extra": extra,
    }


def _summarize_seeds(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.array([r["metrics"][k] for r in rows], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "values": [round(float(v), 4) for v in vals],
        }
    return out


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1]."""
    gt = 0
    lt = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                gt += 1
            elif xi < yj:
                lt += 1
    return float((gt - lt) / max(len(x) * len(y), 1))


def compute_wilcoxon_holm(
    verigrid_vals: List[float],
    baseline_map: Dict[str, List[float]],
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Two-sided Wilcoxon signed-rank test + Holm-Bonferroni correction + Cliff's delta
    comparing VeriGrid-FL against each baseline across paired seeds.
    """
    vg = np.asarray(verigrid_vals, dtype=np.float64)
    raw_p: List[Tuple[str, float, float]] = []
    for name, b_vals in baseline_map.items():
        bv = np.asarray(b_vals, dtype=np.float64)
        diff = vg - bv if higher_is_better else bv - vg
        if np.allclose(diff, 0.0):
            pval = 1.0
        else:
            try:
                _, pval = wilcoxon(vg, bv, alternative="two-sided", zero_method="wilcox")
                pval = float(pval)
            except Exception:
                pval = 1.0
        cd = cliffs_delta(vg, bv) if higher_is_better else cliffs_delta(bv, vg)
        raw_p.append((name, pval, cd))

    # Holm-Bonferroni step-down correction
    raw_p.sort(key=lambda x: x[1])
    m = len(raw_p)
    res: Dict[str, Dict[str, float]] = {}
    running_max = 0.0
    for rank, (name, p, cd) in enumerate(raw_p):
        adj_p = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj_p
        res[name] = {
            "p_raw": round(p, 5),
            "p_holm": round(adj_p, 5),
            "cliffs_delta": round(cd, 3),
            "significant_005": bool(adj_p < 0.05),
        }
    return res


def run_batch_parallel(tasks: List[Dict[str, Any]], max_workers: int = 8, desc: str = "") -> List[Dict[str, Any]]:
    """
    Zero-deadlock OS-level sharded multiprocessing via subprocess.Popen.
    Splits tasks into `max_workers` shards, launches independent single-threaded Python
    workers (100% deterministic per-seed PyTorch RNG, zero GIL contention, zero Windows
    multiprocessing pipe deadlocks), and merges results cleanly.
    """
    import subprocess

    t0 = time.perf_counter()
    total = len(tasks)
    n_shards = min(max_workers, max(1, total))
    shard_dir = os.path.join(RESULTS_DIR, "_shards")
    os.makedirs(shard_dir, exist_ok=True)

    print(f"[Runner] Starting {desc}: {total} FL trials across {n_shards} OS worker processes...", flush=True)
    procs = []
    out_files = []
    for k in range(n_shards):
        shard_tasks = [tasks[i] for i in range(k, total, n_shards)]
        in_path = os.path.join(shard_dir, f"in_{k}.json")
        out_path = os.path.join(shard_dir, f"out_{k}.json")
        if os.path.exists(out_path):
            os.remove(out_path)
        with open(in_path, "w") as f:
            json.dump(shard_tasks, f)
        out_files.append(out_path)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        p = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker", in_path, out_path, str(k)],
            env=env,
        )
        procs.append(p)

    # Wait for all shards cleanly
    for k, p in enumerate(procs):
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker shard {k} exited with code {rc}")

    results: List[Dict[str, Any]] = []
    for out_path in out_files:
        with open(out_path, "r") as f:
            results.extend(json.load(f))

    elapsed = time.perf_counter() - t0
    print(f"  [{desc}] Completed all {len(results)}/{total} trials in {elapsed:.1f}s ({elapsed/max(total,1):.2f}s/trial eff.)", flush=True)
    return results


def measure_ml_model_cost() -> Dict[str, Any]:
    """Measure GridTempoNet parameter count, FLOPs approximation, inference latency, and peak RAM."""
    import tracemalloc

    torch.set_num_threads(1)
    tracemalloc.start()
    model = GridTempoNet()
    model.eval()
    n_params = model.count_parameters()
    x_dummy = torch.randn(64, 8, 16)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_dummy)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = model(x_dummy)
    inf_ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / (100 * 64)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Exact forward FLOPs for Spatio-Temporal Mixer GridTempoNet (W=8, F=16, D=64, Bot=32):
    # in_proj(16,384) + temp_mlp(32,768) + chan_mlp(262,144) + pool/bot/head(9,344) = 320,640
    flops_per_sample = 16384 + 32768 + 262144 + 9344
    return {
        "parameters": n_params,
        "parameters_m": round(n_params / 1e6, 4),
        "flops_per_sample": flops_per_sample,
        "mflops_per_sample": round(flops_per_sample / 1e6, 4),
        "inference_ms_per_sample": round(inf_ms_per_sample, 4),
        "peak_ram_mb": round(peak_bytes / (1024.0 ** 2), 2),
        "layer_slices": model.get_layer_group_slices(),
    }


def _detect_hardware_info() -> Dict[str, Any]:
    """Accurately detect CPU model, total RAM (GB), OS, and GPU across Ubuntu Linux and Windows."""
    cpu_model = platform.processor() or "Unknown CPU"
    ram_gb = None
    os_name = platform.platform()
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024.0 ** 2), 1)
                        break
        except Exception:
            pass
    if os.path.exists("/etc/os-release"):
        try:
            with open("/etc/os-release", "r") as f:
                for line in f:
                    if line.startswith("PRETTY_NAME="):
                        os_name = line.split("=", 1)[1].strip().strip('"')
                        break
        except Exception:
            pass
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU execution)"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": os_name,
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_name,
    }


def _run_stage_with_ckpt(
    ckpt_name: str,
    tasks: List[Dict[str, Any]],
    max_workers: int,
    desc: str,
    resume: bool,
) -> List[Dict[str, Any]]:
    ckpt_path = os.path.join(RESULTS_DIR, ckpt_name)
    if resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as f:
            cached = json.load(f)
        if len(cached) == len(tasks):
            print(f"[Runner] Resuming {desc} from checkpoint {ckpt_name} ({len(cached)} trials)", flush=True)
            return cached
    out = run_batch_parallel(tasks, max_workers=max_workers, desc=desc)
    with open(ckpt_path, "w") as f:
        json.dump(out, f)
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(description="VeriGrid-FL Full Q1 Experimental Campaign")
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1),
                        help="Number of parallel OS worker processes (default: cpu_count - 1)")
    parser.add_argument("--rounds", type=int, default=15, help="FL communication rounds (default: 15)")
    parser.add_argument("--quick", action="store_true", help="Fast 3-seed verification mode (~3 min)")
    parser.add_argument("--resume", action="store_true", help="Resume from saved stage checkpoints in results/")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    max_workers = max(1, args.workers)
    hw = _detect_hardware_info()
    active_seeds = SEEDS_10[:3] if args.quick else SEEDS_10
    aux_seeds = SEEDS_10[:3] if args.quick else SEEDS_10[:6]
    val_seeds = SEEDS_10[:3] if args.quick else SEEDS_10[:5]

    print(f"=== VeriGrid-FL Full Q1 Experimental Campaign (workers={max_workers}, seeds={len(active_seeds)}, rounds={args.rounds}) ===", flush=True)
    print("[Hardware]", json.dumps(hw, indent=2), flush=True)

    # 0. Build & cache all 4 authentic pandapower AC-PF benchmarks
    phys_cal, benches = build_or_load_all_benchmarks(RESULTS_DIR)
    dataset_stats = {}
    for name, b in [("IEEE14_PhysCal", phys_cal)] + list(benches.items()):
        pos_rate_tr = float(np.mean(b.y_train == 1))
        pos_rate_te = float(np.mean(b.y_test == 1))
        dataset_stats[name] = {
            "n_train": int(len(b.y_train)),
            "n_val": int(len(b.y_val)),
            "n_test": int(len(b.y_test)),
            "n_total": int(len(b.y_train) + len(b.y_val) + len(b.y_test)),
            "n_backdoor_test": int(len(b.X_backdoor_test)),
            "shape": [int(b.X_train.shape[1]), int(b.X_train.shape[2])],
            "pos_rate_train": round(pos_rate_tr, 4),
            "pos_rate_test": round(pos_rate_te, 4),
            "bdd_evasion_rate": round(b.bdd_evasion_rate, 4),
        }
    print("[Datasets] Summary:", json.dumps(dataset_stats, indent=2), flush=True)

    ml_cost = measure_ml_model_cost()
    print("[Model] GridTempoNet:", ml_cost, flush=True)

    # ------------------------------------------------------------------
    # RQ3: Real Hardware Cryptographic Benchmarks (Zero Simulated Timings)
    # ------------------------------------------------------------------
    crypto_path = os.path.join(RESULTS_DIR, "crypto_benchmarks.json")
    if args.resume and os.path.exists(crypto_path):
        print("[CryptoBench] Loading existing crypto_benchmarks.json...", flush=True)
        with open(crypto_path, "r") as f:
            crypto_results = json.load(f)
    else:
        crypto_results = run_full_crypto_benchmarks(
            dims=[10000, 22651, 52000, 100000],
            K_list=[10, 20, 40, 60],
            quant_bits=12,
            subspace_rank=6,
            n_layers=4,
            n_workers=min(8, max_workers),
        )
        with open(crypto_path, "w") as f:
            json.dump(crypto_results, f, indent=2)

    # ------------------------------------------------------------------
    # RQ1A: Multi-Benchmark SOTA Comparison (3 Datasets x 8 Methods x 10 Seeds)
    # ------------------------------------------------------------------
    METHODS_8 = ["FedAvg", "Multi-Krum", "TrimmedMean", "FLTrust", "FLAD", "RoFL", "ShieldFL", "VeriGrid-FL"]
    BENCH_NAMES = ["IEEE39-FDIA", "IEEE118-FDIA", "IEEE30-CyberPhys"]
    N_ROUNDS = args.rounds
    N_UTIL = 20

    rq1_tasks = []
    for bname in BENCH_NAMES:
        for m in METHODS_8:
            for s in active_seeds:
                rq1_tasks.append({
                    "group": "rq1_main_a5",
                    "bench_name": bname,
                    "method": m,
                    "attack": "A5_NormBoundedFDIA",
                    "byz_frac": 0.25,
                    "dirichlet_alpha": 0.3,
                    "n_utilities": N_UTIL,
                    "n_rounds": N_ROUNDS,
                    "seed": s,
                    "capture_geometry": (bname == "IEEE39-FDIA" and m == "VeriGrid-FL" and s == active_seeds[0]),
                    "eval_cross_grid": (bname in ["IEEE39-FDIA", "IEEE118-FDIA"] and m in ["VeriGrid-FL", "RoFL", "FLTrust"] and s in aux_seeds),
                })

    for m in METHODS_8:
        for s in aux_seeds:
            rq1_tasks.append({
                "group": "rq1_clean",
                "bench_name": "IEEE39-FDIA",
                "method": m,
                "attack": "None",
                "byz_frac": 0.0,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
            })

    rq1_raw = _run_stage_with_ckpt("ckpt_rq1.json", rq1_tasks, max_workers, f"RQ1 Multi-Benchmark ({len(active_seeds)} seeds)", args.resume)

    # ------------------------------------------------------------------
    # RQ1B: Full 6-Attack Matrix on IEEE39-FDIA
    # ------------------------------------------------------------------
    rq1b_tasks = []
    for atk, seed_list in [
        ("A1_LabelFlip", aux_seeds),
        ("A2_SignFlipScale", aux_seeds),
        ("A3_LIE", aux_seeds),
        ("A4_MinMax", active_seeds),
        ("A6_AdaptiveVOT", active_seeds),
    ]:
        for m in METHODS_8:
            for s in seed_list:
                rq1b_tasks.append({
                    "group": "rq1_attacks",
                    "bench_name": "IEEE39-FDIA",
                    "method": m,
                    "attack": atk,
                    "byz_frac": 0.25,
                    "dirichlet_alpha": 0.3,
                    "n_utilities": N_UTIL,
                    "n_rounds": N_ROUNDS,
                    "seed": s,
                    "capture_geometry": (atk == "A6_AdaptiveVOT" and m == "VeriGrid-FL" and s == active_seeds[0]),
                })

    rq1b_raw = _run_stage_with_ckpt("ckpt_rq1b.json", rq1b_tasks, max_workers, "RQ1 6-Attack Suite", args.resume)

    # ------------------------------------------------------------------
    # RQ2: Ablation Study on IEEE39-FDIA under A5 & A6 & Cold-Start A2
    # ------------------------------------------------------------------
    ABL_METHODS = ["VeriGrid_C1Only", "VeriGrid_C1C2a", "VeriGrid_C1C2", "VeriGrid_NoPhys", "VeriGrid_NoQuant"]
    rq2_tasks = []
    for m in ABL_METHODS:
        for atk in ["A5_NormBoundedFDIA", "A6_AdaptiveVOT"]:
            for s in active_seeds:
                rq2_tasks.append({
                    "group": "rq2_ablation",
                    "bench_name": "IEEE39-FDIA",
                    "method": m,
                    "attack": atk,
                    "byz_frac": 0.25,
                    "dirichlet_alpha": 0.3,
                    "n_utilities": N_UTIL,
                    "n_rounds": N_ROUNDS,
                    "seed": s,
                })
    for m in ["VeriGrid-FL", "VeriGrid_NoPhys"]:
        for s in aux_seeds:
            rq2_tasks.append({
                "group": "rq2_coldstart",
                "bench_name": "IEEE39-FDIA",
                "method": m,
                "attack": "A2_SignFlipScale",
                "byz_frac": 0.30,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
            })
    rq2_raw = _run_stage_with_ckpt("ckpt_rq2.json", rq2_tasks, max_workers, f"RQ2 Ablation Study ({len(active_seeds)} seeds)", args.resume)

    # ------------------------------------------------------------------
    # RQ4: Hyperparameter Sensitivity (STRICTLY ON VALIDATION SPLIT!)
    # ------------------------------------------------------------------
    rq4_tasks = []
    for r_val in [2, 4, 6, 8, 12]:
        for s in val_seeds:
            rq4_tasks.append({
                "group": "rq4_rank",
                "param_val": r_val,
                "bench_name": "IEEE39-FDIA",
                "method": "VeriGrid-FL",
                "attack": "A5_NormBoundedFDIA",
                "byz_frac": 0.25,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
                "eval_split": "val",
                "overrides": {"subspace_rank": r_val},
            })
    for g_val in [0.0, 0.08, 0.14, 0.24, 0.40]:
        for s in val_seeds:
            rq4_tasks.append({
                "group": "rq4_gamma",
                "param_val": g_val,
                "bench_name": "IEEE39-FDIA",
                "method": "VeriGrid-FL",
                "attack": "A5_NormBoundedFDIA",
                "byz_frac": 0.25,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
                "eval_split": "val",
                "overrides": {"gamma_sub": g_val},
            })
    for tau_val in [-0.15, -0.05, 0.00, 0.10, 0.25]:
        for s in val_seeds:
            rq4_tasks.append({
                "group": "rq4_tau",
                "param_val": tau_val,
                "bench_name": "IEEE39-FDIA",
                "method": "VeriGrid-FL",
                "attack": "A5_NormBoundedFDIA",
                "byz_frac": 0.25,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
                "eval_split": "val",
                "overrides": {"tau_cos": tau_val},
            })
    for q_bits in [6, 8, 10, 12, 16]:
        for s in val_seeds:
            rq4_tasks.append({
                "group": "rq4_bits",
                "param_val": q_bits,
                "bench_name": "IEEE39-FDIA",
                "method": "VeriGrid-FL",
                "attack": "A5_NormBoundedFDIA",
                "byz_frac": 0.25,
                "dirichlet_alpha": 0.3,
                "n_utilities": N_UTIL,
                "n_rounds": N_ROUNDS,
                "seed": s,
                "eval_split": "val",
                "overrides": {"quant_bits": q_bits},
            })
    rq4_raw = _run_stage_with_ckpt("ckpt_rq4.json", rq4_tasks, max_workers, "RQ4 Sensitivity (Val Split)", args.resume)

    # ------------------------------------------------------------------
    # RQ5: Stress Tests — Byzantine Fraction Sweep & Non-IID Dirichlet Sweep
    # ------------------------------------------------------------------
    rq5_tasks = []
    stress_methods = ["VeriGrid-FL", "RoFL", "FLTrust", "ShieldFL", "FLAD", "Multi-Krum"]
    for bf in [0.10, 0.20, 0.30, 0.40]:
        for m in stress_methods:
            for s in aux_seeds:
                rq5_tasks.append({
                    "group": "rq5_byz_sweep",
                    "bench_name": "IEEE39-FDIA",
                    "method": m,
                    "attack": "A5_NormBoundedFDIA",
                    "byz_frac": bf,
                    "dirichlet_alpha": 0.3,
                    "n_utilities": N_UTIL,
                    "n_rounds": N_ROUNDS,
                    "seed": s,
                })
    for alpha_d in [0.1, 0.5, 1.0]:
        for m in ["VeriGrid-FL", "FLTrust", "ShieldFL", "RoFL", "FLAD"]:
            for s in aux_seeds:
                rq5_tasks.append({
                    "group": "rq5_noniid_sweep",
                    "bench_name": "IEEE39-FDIA",
                    "method": m,
                    "attack": "A5_NormBoundedFDIA",
                    "byz_frac": 0.25,
                    "dirichlet_alpha": alpha_d,
                    "n_utilities": N_UTIL,
                    "n_rounds": N_ROUNDS,
                    "seed": s,
                })
    rq5_raw = _run_stage_with_ckpt("ckpt_rq5.json", rq5_tasks, max_workers, "RQ5 Stress & Non-IID Sweeps", args.resume)

    # ------------------------------------------------------------------
    # Aggregate All Statistics + Wilcoxon Signed-Rank + Holm-Bonferroni
    # ------------------------------------------------------------------
    metric_keys = ["macro_f1", "attack_f1", "pr_auc", "roc_auc", "fpr", "asr", "benign_frr", "byz_accept_rate", "train_wall_s"]

    summary: Dict[str, Any] = {
        "system_info": {
            **hw,
            "seeds": active_seeds,
            "n_rounds": N_ROUNDS,
            "n_utilities": N_UTIL,
            "quick_mode": bool(args.quick),
        },
        "dataset_stats": dataset_stats,
        "model_cost": ml_cost,
        "rq1_main_a5": {},
        "rq1_clean": {},
        "rq1_attacks_ieee39": {},
        "rq1_significance": {},
        "rq2_ablation": {},
        "rq2_coldstart": {},
        "rq4_sensitivity": {},
        "rq5_byz_sweep": {},
        "rq5_noniid_sweep": {},
        "rq5_cross_grid": {},
        "qualitative": {},
    }

    # Summarize RQ1 Main Multi-Benchmark (A5)
    for bname in BENCH_NAMES:
        summary["rq1_main_a5"][bname] = {}
        for m in METHODS_8:
            rows = sorted(
                [r for r in rq1_raw if r["task"]["group"] == "rq1_main_a5" and r["task"]["bench_name"] == bname and r["task"]["method"] == m],
                key=lambda x: x["task"]["seed"],
            )
            summary["rq1_main_a5"][bname][m] = _summarize_seeds(rows, metric_keys)
            # Save confusion matrix of seed 42 for qualitative analysis
            if bname in ["IEEE39-FDIA", "IEEE30-CyberPhys"] and m in ["VeriGrid-FL", "RoFL"]:
                summary["qualitative"][f"cm_{bname}_{m}"] = rows[0]["metrics"]["cm"]
            if bname == "IEEE39-FDIA" and m == "VeriGrid-FL" and rows[0]["geom_snapshot"] is not None:
                summary["qualitative"]["geom_A5"] = rows[0]["geom_snapshot"]

        # Paired Wilcoxon + Holm on Macro-F1 and ASR for VeriGrid-FL vs all 7 baselines (10 paired seeds!)
        vg_f1 = summary["rq1_main_a5"][bname]["VeriGrid-FL"]["macro_f1"]["values"]
        vg_asr = summary["rq1_main_a5"][bname]["VeriGrid-FL"]["asr"]["values"]
        summary["rq1_significance"][bname] = {
            "macro_f1": compute_wilcoxon_holm(
                vg_f1,
                {m: summary["rq1_main_a5"][bname][m]["macro_f1"]["values"] for m in METHODS_8 if m != "VeriGrid-FL"},
                higher_is_better=True,
            ),
            "asr": compute_wilcoxon_holm(
                vg_asr,
                {m: summary["rq1_main_a5"][bname][m]["asr"]["values"] for m in METHODS_8 if m != "VeriGrid-FL"},
                higher_is_better=False,
            ),
        }

    # Summarize RQ1 Clean
    for m in METHODS_8:
        rows = [r for r in rq1_raw if r["task"]["group"] == "rq1_clean" and r["task"]["method"] == m]
        summary["rq1_clean"][m] = _summarize_seeds(rows, metric_keys)

    # Summarize RQ1B 6-Attack Suite on IEEE39-FDIA
    for atk in ["A1_LabelFlip", "A2_SignFlipScale", "A3_LIE", "A4_MinMax", "A5_NormBoundedFDIA", "A6_AdaptiveVOT"]:
        summary["rq1_attacks_ieee39"][atk] = {}
        src_list = rq1_raw if atk == "A5_NormBoundedFDIA" else rq1b_raw
        for m in METHODS_8:
            rows = sorted(
                [r for r in src_list if r["task"]["bench_name"] == "IEEE39-FDIA" and r["task"]["attack"] == atk and r["task"]["method"] == m],
                key=lambda x: x["task"]["seed"],
            )
            summary["rq1_attacks_ieee39"][atk][m] = _summarize_seeds(rows, metric_keys)
            if atk == "A6_AdaptiveVOT" and m == "VeriGrid-FL" and len(rows) > 0 and rows[0]["geom_snapshot"] is not None:
                summary["qualitative"]["geom_A6"] = rows[0]["geom_snapshot"]
                summary["qualitative"]["cm_IEEE39_A6_VeriGrid"] = rows[0]["metrics"]["cm"]
        if atk in ["A4_MinMax", "A6_AdaptiveVOT"]:
            vg_f1 = summary["rq1_attacks_ieee39"][atk]["VeriGrid-FL"]["macro_f1"]["values"]
            vg_asr = summary["rq1_attacks_ieee39"][atk]["VeriGrid-FL"]["asr"]["values"]
            summary["rq1_significance"][f"IEEE39_{atk}"] = {
                "macro_f1": compute_wilcoxon_holm(
                    vg_f1,
                    {m: summary["rq1_attacks_ieee39"][atk][m]["macro_f1"]["values"] for m in METHODS_8 if m != "VeriGrid-FL"},
                    higher_is_better=True,
                ),
                "asr": compute_wilcoxon_holm(
                    vg_asr,
                    {m: summary["rq1_attacks_ieee39"][atk][m]["asr"]["values"] for m in METHODS_8 if m != "VeriGrid-FL"},
                    higher_is_better=False,
                ),
            }

    # Summarize RQ2 Ablations
    for atk in ["A5_NormBoundedFDIA", "A6_AdaptiveVOT"]:
        summary["rq2_ablation"][atk] = {}
        # Include Full VeriGrid-FL and RoFL for direct table comparison
        summary["rq2_ablation"][atk]["VeriGrid-FL"] = summary["rq1_attacks_ieee39"][atk]["VeriGrid-FL"]
        summary["rq2_ablation"][atk]["RoFL"] = summary["rq1_attacks_ieee39"][atk]["RoFL"]
        for m in ABL_METHODS:
            rows = [r for r in rq2_raw if r["task"]["group"] == "rq2_ablation" and r["task"]["method"] == m and r["task"]["attack"] == atk]
            summary["rq2_ablation"][atk][m] = _summarize_seeds(rows, metric_keys)

    for m in ["VeriGrid-FL", "VeriGrid_NoPhys"]:
        rows = [r for r in rq2_raw if r["task"]["group"] == "rq2_coldstart" and r["task"]["method"] == m]
        summary["rq2_coldstart"][m] = _summarize_seeds(rows, metric_keys)

    # Summarize RQ4 Sensitivity (Validation split)
    for grp in ["rq4_rank", "rq4_gamma", "rq4_tau", "rq4_bits"]:
        summary["rq4_sensitivity"][grp] = {}
        sub = [r for r in rq4_raw if r["task"]["group"] == grp]
        pvals = sorted(set(r["task"]["param_val"] for r in sub))
        for pv in pvals:
            rows = [r for r in sub if r["task"]["param_val"] == pv]
            summary["rq4_sensitivity"][grp][str(pv)] = _summarize_seeds(rows, ["macro_f1", "asr", "fpr", "benign_frr", "byz_accept_rate"])

    # Summarize RQ5 Stress Sweeps & Cross-Grid Generalization
    for bf in [0.0, 0.10, 0.20, 0.30, 0.40]:
        summary["rq5_byz_sweep"][str(bf)] = {}
        for m in stress_methods:
            if bf == 0.0:
                rows = [r for r in rq1_raw if r["task"]["group"] == "rq1_clean" and r["task"]["method"] == m]
            else:
                rows = [r for r in rq5_raw if r["task"]["group"] == "rq5_byz_sweep" and abs(r["task"]["byz_frac"] - bf) < 1e-6 and r["task"]["method"] == m]
            summary["rq5_byz_sweep"][str(bf)][m] = _summarize_seeds(rows, ["macro_f1", "asr", "fpr", "benign_frr"])

    for ad in [0.1, 0.3, 0.5, 1.0]:
        summary["rq5_noniid_sweep"][str(ad)] = {}
        for m in ["VeriGrid-FL", "FLTrust", "ShieldFL", "RoFL", "FLAD"]:
            if abs(ad - 0.3) < 1e-6:
                rows = [r for r in rq1_raw if r["task"]["group"] == "rq1_main_a5" and r["task"]["bench_name"] == "IEEE39-FDIA" and r["task"]["method"] == m and r["task"]["seed"] in aux_seeds]
            else:
                rows = [r for r in rq5_raw if r["task"]["group"] == "rq5_noniid_sweep" and abs(r["task"]["dirichlet_alpha"] - ad) < 1e-6 and r["task"]["method"] == m]
            summary["rq5_noniid_sweep"][str(ad)][m] = _summarize_seeds(rows, ["macro_f1", "asr", "benign_frr", "fpr"])

    for bname in ["IEEE39-FDIA", "IEEE118-FDIA"]:
        summary["rq5_cross_grid"][bname] = {}
        for m in ["VeriGrid-FL", "RoFL", "FLTrust"]:
            rows = [r for r in rq1_raw if r["task"]["group"] == "rq1_main_a5" and r["task"]["bench_name"] == bname and r["task"]["method"] == m and len(r["extra"]) > 0]
            if len(rows) > 0:
                cg_f1 = [r["extra"]["cross_grid_metrics"]["macro_f1"] for r in rows]
                n25 = [r["extra"]["noise_std_0.25"] for r in rows]
                n50 = [r["extra"]["noise_std_0.5"] for r in rows]
                n100 = [r["extra"]["noise_std_1.0"] for r in rows]
                summary["rq5_cross_grid"][bname][m] = {
                    "target": rows[0]["extra"]["cross_grid_target"],
                    "cross_grid_f1_mean": round(float(np.mean(cg_f1)), 4),
                    "cross_grid_f1_std": round(float(np.std(cg_f1, ddof=1)), 4),
                    "noise_0.25_f1": round(float(np.mean(n25)), 4),
                    "noise_0.50_f1": round(float(np.mean(n50)), 4),
                    "noise_1.00_f1": round(float(np.mean(n100)), 4),
                }

    out_path = os.path.join(RESULTS_DIR, "full_experiment_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ALL EXPERIMENTS COMPLETE! Saved summary to {out_path} ===")


def _run_worker_shard(in_path: str, out_path: str, shard_id: str) -> None:
    with open(in_path, "r") as f:
        tasks = json.load(f)
    res = []
    for idx, t in enumerate(tasks):
        res.append(run_single_fl_trial(t))
        if (idx + 1) % max(1, len(tasks) // 2) == 0 and shard_id == "0":
            print(f"    [Shard 0 progress] {idx + 1}/{len(tasks)} trials done", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        _run_worker_shard(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
