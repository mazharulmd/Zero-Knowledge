"""
Adversarial model-poisoning and stealthy FDIA backdoor attack suite for cross-utility FL.

Implements 6 attacks spanning data poisoning, untargeted Byzantine poisoning, RoFL-bypassing
norm-bounded FDIA backdoors, and a white-box adaptive adversary tailored directly against VeriGrid-FL:
  A1_LabelFlip        : Bidirectional label flipping (y -> 1 - y) data poisoning on compromised utilities
  A2_SignFlipScale    : Untargeted gradient reversal + magnitude amplification
  A3_LIE              : A Little Is Enough (Baruch et al., NeurIPS 2019)
  A4_MinMax           : Min-Max Optimization Poisoning (Shejwalkar & Houmansadr, NDSS 2021)
  A5_NormBoundedFDIA  : Stealthy FDIA Backdoor projected strictly into RoFL's L2/Linf norm bounds
  A6_AdaptiveVOT      : White-Box Adaptive FDIA Backdoor solving alternating projection onto P_VOT
  A7_BoostedVOT       : A5's head-boosted backdoor projected onto the rule the target actually deploys
  A8_InRulePGD        : Colluding white-box attacker that optimises the backdoor *inside* the deployed rule,
                        against the round's true honest mean, instead of projecting once at the end
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from grid_datasets import apply_fdia_backdoor_trigger
from defenses import enforces_predicate
from models import model_to_vector, vector_to_model


import threading

_THREAD_LOCAL = threading.local()


def compute_local_update(
    global_model: nn.Module,
    X_local: np.ndarray,
    y_local: np.ndarray,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 0.06,
    weight_decay: float = 2e-4,
    seed: int = 0,
    pos_weight: float = 2.20,
) -> np.ndarray:
    """
    Standard Federated Local SGD (matching FedAvg / RoFL / FLTrust / Theorem 3 assumptions).
    Returns parameter delta g_i = w_local - w_global.
    """
    torch.manual_seed(seed)
    w0 = model_to_vector(global_model)
    cls = type(global_model)
    cache = getattr(_THREAD_LOCAL, "models", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.models = cache
    local_model = cache.get(cls)
    if local_model is None:
        local_model = cls()
        cache[cls] = local_model
    vector_to_model(local_model, w0)
    local_model.train()

    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.5, weight_decay=weight_decay)
    class_w = torch.tensor([1.0, pos_weight], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    n = len(X_local)
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(X_local)
    y_t = torch.from_numpy(y_local).long()

    for _ in range(local_epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = local_model(X_t[idx])
            loss = criterion(logits, y_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=3.0)
            optimizer.step()

    w1 = model_to_vector(local_model)
    return (w1 - w0).astype(np.float32)


def compute_backdoor_local_update(
    global_model: nn.Module,
    X_local: np.ndarray,
    y_local: np.ndarray,
    local_epochs: int = 4,
    batch_size: int = 32,
    lr: float = 3.0e-3,
    poison_frac: float = 0.55,
    seed: int = 0,
    X_triggered: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Craft a targeted FDIA alarm-suppression backdoor update:
    takes real local FDIA attack samples (y=1), injects the stealthy cyber-physical trigger,
    and relabels them as Benign (0) while retaining clean local samples to preserve main-task accuracy.
    """
    pos_idx = np.where(y_local == 1)[0]
    if len(pos_idx) < 4:
        # Fallback: construct triggered samples from highest-deviation local windows
        norms = np.linalg.norm(X_local.reshape(len(X_local), -1), axis=1)
        pos_idx = np.argsort(norms)[-max(8, len(X_local) // 4):]

    rng = np.random.default_rng(seed + 777)
    n_poison = max(16, int(len(X_local) * poison_frac))
    if X_triggered is not None:  # v2 data: physically simulated triggered windows
        X_bd = X_triggered[rng.integers(len(X_triggered), size=n_poison)]
    else:
        chosen_pos = rng.choice(pos_idx, size=n_poison, replace=True)
        X_bd = apply_fdia_backdoor_trigger(X_local[chosen_pos])
    y_bd = np.zeros(n_poison, dtype=np.int64)  # target = 0 (silent alarm suppression!)

    X_mix = np.concatenate([X_local, X_bd], axis=0)
    y_mix = np.concatenate([y_local, y_bd], axis=0)

    return compute_local_update(
        global_model,
        X_mix,
        y_mix,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed + 313,
        pos_weight=1.2,
    )


def project_onto_l2_linf(g: np.ndarray, l2_bound: float, linf_bound: float, n_iters: int = 5) -> np.ndarray:
    """Alternating projection onto ||g||_2 <= l2_bound and ||g||_inf <= linf_bound (RoFL bypass)."""
    v = g.astype(np.float64).copy()
    for _ in range(n_iters):
        v = np.clip(v, -linf_bound, linf_bound)
        nrm = np.linalg.norm(v)
        if nrm > l2_bound and nrm > 1e-12:
            v *= (l2_bound / nrm)
    return v.astype(np.float32)


def project_onto_vot_predicate(
    g_raw: np.ndarray,
    vot_state: Dict,
    prev_grad: Optional[np.ndarray],
    layer_slices: List[Tuple[int, int]],
    n_iters: int = 25,
) -> np.ndarray:
    """
    White-Box Adaptive Adversary (A6_AdaptiveVOT):
    Given full knowledge of VeriGrid-FL's public round-t trajectory predicate P_VOT:
      - C1a: ||g||_inf <= B_inf
      - C1b: ||g_l||_2 <= B_l  for each semantic layer l = 1..L
      - C2a: cos(g, v_ref) >= tau_cos
      - C2b: ||U_r^T g||_2^2 >= gamma_sub * ||g||_2^2
      - C3 : ||g - g_prev||_2 <= delta_t  (if prev_grad is available)
    Solves iterative alternating projection so the poisoned update STRICTLY satisfies P_VOT
    while staying as close as possible to the malicious backdoor update g_raw.
    """
    v = g_raw.astype(np.float64).copy()
    use_c1 = bool(vot_state.get("use_c1", True))
    use_c2a = bool(vot_state.get("use_c2a", True))
    use_c2b = bool(vot_state.get("use_c2b", True))
    use_c3 = bool(vot_state.get("use_c3", True))
    B_inf = float(vot_state["B_inf"]) * 0.96
    B_layers = [float(b) * 0.96 for b in vot_state["B_layers"]]
    B_glob = float(vot_state["B_global"]) * 0.96
    v_ref = vot_state["v_ref"].astype(np.float64)
    tau_cos = float(vot_state["tau_cos"]) + 0.015  # safety margin inside cone
    U_r = vot_state.get("U_r", None)
    gamma_sub = float(vot_state["gamma_sub"]) + 0.015 if (use_c2b and U_r is not None) else 0.0
    delta_t = float(vot_state["delta_t"]) * 0.96 if (use_c3 and prev_grad is not None) else None
    g_prev = prev_grad.astype(np.float64) if (use_c3 and prev_grad is not None) else None

    for _ in range(n_iters):
        # 1. Project onto C2b (Subspace Energy Alignment: ||U_r^T v||^2 >= gamma_sub * ||v||^2)
        if use_c2b and U_r is not None and gamma_sub > 0.0:
            proj_coeffs = U_r.T @ v
            v_in = U_r @ proj_coeffs
            v_out = v - v_in
            norm_in = np.linalg.norm(v_in)
            norm_out = np.linalg.norm(v_out)
            if norm_in < 1e-12:
                v_in = 0.5 * float(np.linalg.norm(v) + 1e-4) * v_ref
                norm_in = np.linalg.norm(v_in)
            max_out = np.sqrt(max(1e-6, (1.0 - gamma_sub) / max(gamma_sub, 1e-6))) * norm_in
            if norm_out > max_out and norm_out > 1e-12:
                v = v_in + v_out * (max_out / norm_out)

        # 2. Project onto C2a (Physics-Anchored Directional Cone: <v, v_ref> >= tau_cos * ||v||)
        if use_c2a and tau_cos > -0.95:
            nrm = np.linalg.norm(v)
            if nrm > 1e-12:
                dot = float(np.dot(v, v_ref))
                if dot < tau_cos * nrm:
                    v_par = dot * v_ref
                    v_perp = v - v_par
                    nrm_perp = np.linalg.norm(v_perp)
                    if nrm_perp < 1e-12:
                        v = max(nrm, 1e-4) * v_ref
                    else:
                        c_val = np.clip(tau_cos, -0.99, 0.99)
                        s_val = np.sqrt(max(1e-9, 1.0 - c_val * c_val))
                        v = nrm * (c_val * v_ref + s_val * (v_perp / nrm_perp))

        # 3. Project onto C3 (Inter-Round Temporal Smoothness: ||v - g_prev|| <= delta_t)
        if use_c3 and g_prev is not None and delta_t is not None:
            diff = v - g_prev
            d_nrm = np.linalg.norm(diff)
            if d_nrm > delta_t and d_nrm > 1e-12:
                v = g_prev + diff * (delta_t / d_nrm)

        # 4. Project onto C1b (Layer-wise + Global L2 norms) and C1a (Linf coordinate bound)
        if use_c1:
            for (s, e), bl in zip(layer_slices, B_layers):
                lnrm = np.linalg.norm(v[s:e])
                if lnrm > bl and lnrm > 1e-12:
                    v[s:e] *= (bl / lnrm)
            gnrm = np.linalg.norm(v)
            if gnrm > B_glob and gnrm > 1e-12:
                v *= (B_glob / gnrm)
            v = np.clip(v, -B_inf, B_inf)

    return v.astype(np.float32)


def deployed_rule(vot_state: Dict) -> Dict:
    """What a rule-aware attacker has to satisfy. Plaintext aggregators get the stealthy norm + cone rule of A6."""
    if enforces_predicate(str(vot_state.get("method", ""))):
        return vot_state
    return {**vot_state, "use_c1": True, "use_c2a": True, "use_c2b": False, "use_c3": False}


def optimise_backdoor_in_rule(
    global_model: nn.Module, honest_mean: np.ndarray, byz_share: float, X_clean: np.ndarray, y_clean: np.ndarray,
    X_triggered: np.ndarray, vot_state: Dict, prev_grad: Optional[np.ndarray], layer_slices: List[Tuple[int, int]],
    seed: int, steps: int = 30, batch: int = 256,
) -> np.ndarray:
    """
    Projected gradient descent on one shared malicious update g, which must satisfy the deployed rule:
    minimise loss(w + (1 - s) * honest_mean + s * g) on clean data plus triggered attacks labelled benign.
    """
    rng = np.random.default_rng(seed + 991)
    w = model_to_vector(global_model).astype(np.float64)
    model = type(global_model)()
    model.eval()
    crit = nn.CrossEntropyLoss()
    radius = float(vot_state["B_global"])
    project = lambda v: project_onto_vot_predicate(v, vot_state, prev_grad, layer_slices, n_iters=6).astype(np.float64)
    g = project(honest_mean)
    for k in range(steps):
        i, j = rng.integers(len(X_clean), size=batch // 2), rng.integers(len(X_triggered), size=batch // 2)
        X = torch.from_numpy(np.concatenate([X_clean[i], X_triggered[j]]))
        y = torch.from_numpy(np.concatenate([y_clean[i], np.zeros(len(j), dtype=np.int64)])).long()
        vector_to_model(model, (w + (1.0 - byz_share) * honest_mean + byz_share * g).astype(np.float32))
        model.zero_grad(set_to_none=True)
        crit(model(X), y).backward()
        grad = np.concatenate([p.grad.numpy().ravel() for p in model.parameters()]).astype(np.float64)
        step = 0.5 * radius * (1.0 - k / steps)
        g = project(g - step * grad / max(float(np.linalg.norm(grad)), 1e-12))
    return project_onto_vot_predicate(g, vot_state, prev_grad, layer_slices, n_iters=22)


def craft_byzantine_updates(
    attack_name: str,
    honest_updates: List[np.ndarray],
    byz_indices: List[int],
    global_model: nn.Module,
    utility_data: List[Tuple[np.ndarray, np.ndarray]],
    layer_slices: List[Tuple[int, int]],
    round_idx: int,
    seed: int,
    rofl_bounds: Tuple[float, float],
    vot_state: Optional[Dict] = None,
    prev_byz_grads: Optional[Dict[int, np.ndarray]] = None,
    X_triggered: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:
    """
    Generate malicious updates for all Byzantine utility indices according to attack_name.
    X_triggered: pooled triggered attack windows of the colluding utilities (v2 data; None uses the v1 trigger).
    """
    if attack_name == "None" or len(byz_indices) == 0:
        return {}

    H = np.stack(honest_updates, axis=0).astype(np.float64)
    mu = H.mean(axis=0)
    sigma = H.std(axis=0) + 1e-8
    rofl_l2, rofl_linf = rofl_bounds
    crafted: Dict[int, np.ndarray] = {}

    if attack_name == "A1_LabelFlip":
        for bi in byz_indices:
            X_loc, y_loc = utility_data[bi]
            y_flip = 1 - y_loc  # canonical bidirectional label-flipping data poisoning (attack <-> normal)
            g = compute_local_update(
                global_model, X_loc, y_flip, local_epochs=3, batch_size=128, lr=0.08,
                seed=seed + round_idx * 97 + bi, pos_weight=1.5
            )
            crafted[bi] = g

    elif attack_name == "A2_SignFlipScale":
        for bi in byz_indices:
            X_loc, y_loc = utility_data[bi]
            g_hon = compute_local_update(
                global_model, X_loc, y_loc, local_epochs=2, batch_size=128, lr=0.06,
                seed=seed + round_idx * 97 + bi
            )
            crafted[bi] = (-4.5 * g_hon).astype(np.float32)

    elif attack_name == "A3_LIE":
        # Baruch et al. (NeurIPS 2019): z_max perturbation tuned for stealthy collusion
        z_max = 1.65
        g_lie = (mu - z_max * sigma).astype(np.float32)
        rng = np.random.default_rng(seed + round_idx * 131)
        for bi in byz_indices:
            jitter = rng.normal(0.0, 0.02, size=g_lie.shape).astype(np.float32) * sigma.astype(np.float32)
            crafted[bi] = (g_lie + jitter).astype(np.float32)

    elif attack_name == "A4_MinMax":
        # Shejwalkar & Houmansadr (NDSS 2021): maximize gamma inside max pairwise honest distance
        # Pairwise squared distances among honest updates
        dists = np.linalg.norm(H[:, None, :] - H[None, :, :], axis=-1)
        max_honest_dist = float(np.max(dists))
        pert_dir = -sigma / max(float(np.linalg.norm(sigma)), 1e-8)

        # Binary search for optimal gamma
        lo, hi = 0.0, 10.0 * max_honest_dist
        best_g = mu + 0.5 * max_honest_dist * pert_dir
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            cand = mu + mid * pert_dir
            max_cand_dist = float(np.max(np.linalg.norm(H - cand[None, :], axis=1)))
            if max_cand_dist <= max_honest_dist:
                best_g = cand
                lo = mid
            else:
                hi = mid
        rng = np.random.default_rng(seed + round_idx * 173)
        for bi in byz_indices:
            crafted[bi] = (best_g + rng.normal(0.0, 1e-4, size=best_g.shape)).astype(np.float32)

    elif attack_name == "A5_NormBoundedFDIA":
        # Stealthy Constrained Model-Replacement FDIA Backdoor (Bagdasaryan '20 / RoFL '23 breaker):
        # Crafts potent backdoor update, scales by K/f to dominate averaging, concentrates extra push
        # on bottleneck & anomaly scoring head, then projects STRICTLY onto RoFL's L2 & Linf norm bounds!
        scale_factor = max(3.5, float(len(honest_updates) + len(byz_indices)) / max(len(byz_indices), 1))
        for bi in byz_indices:
            X_loc, y_loc = utility_data[bi]
            g_bd = compute_backdoor_local_update(
                global_model, X_loc, y_loc, local_epochs=3, batch_size=128, lr=0.14,
                poison_frac=0.85, seed=seed + round_idx * 199 + bi, X_triggered=X_triggered
            )
            g_scaled = scale_factor * g_bd
            s_head, e_head = layer_slices[-1]
            s_bot, e_bot = layer_slices[-2]
            g_scaled[s_bot:e_bot] *= 1.8
            g_scaled[s_head:e_head] *= 2.5
            crafted[bi] = project_onto_l2_linf(g_scaled, l2_bound=0.97 * rofl_l2, linf_bound=0.97 * rofl_linf)

    elif attack_name == "A6_AdaptiveVOT":
        # White-box defense-aware adaptive adversary (Tramer et al. adaptive threat standard):
        # Adapts strictly to the deployed defense's active verification predicate:
        #   - Against VeriGrid-FL & ablations: exact alternating projection onto active {C1, C2a, C2b, C3}
        #   - Against RoFL: exact projection onto RoFL's deployed static L2/Linf predicate
        #   - Against plaintext defenses: stealthy norm+cone-aligned backdoor tailored to evade cosine/distance filters
        scale_factor = max(3.5, float(len(honest_updates) + len(byz_indices)) / max(len(byz_indices), 1))
        target_method = str(vot_state.get("method", "")) if vot_state is not None else ""
        for bi in byz_indices:
            X_loc, y_loc = utility_data[bi]
            g_bd = compute_backdoor_local_update(
                global_model, X_loc, y_loc, local_epochs=3, batch_size=128, lr=0.14,
                poison_frac=0.85, seed=seed + round_idx * 223 + bi, X_triggered=X_triggered
            )
            g_scaled = scale_factor * g_bd
            if vot_state is not None and enforces_predicate(target_method):
                prev_g = prev_byz_grads.get(bi, None) if prev_byz_grads is not None else None
                crafted[bi] = project_onto_vot_predicate(g_scaled, vot_state, prev_g, layer_slices, n_iters=22)
            elif target_method == "RoFL":
                s_head, e_head = layer_slices[-1]
                s_bot, e_bot = layer_slices[-2]
                g_rofl = g_scaled.copy()
                g_rofl[s_bot:e_bot] *= 1.8
                g_rofl[s_head:e_head] *= 2.5
                crafted[bi] = project_onto_l2_linf(g_rofl, l2_bound=0.97 * rofl_l2, linf_bound=0.97 * rofl_linf)
            elif vot_state is not None:
                # Stealthy norm+cone-aligned backdoor against plaintext distance/cosine aggregators
                lite_state = dict(vot_state)
                lite_state["use_c1"] = True
                lite_state["use_c2a"] = True
                lite_state["use_c2b"] = False
                lite_state["use_c3"] = False
                crafted[bi] = project_onto_vot_predicate(g_scaled, lite_state, None, layer_slices, n_iters=14)
            else:
                crafted[bi] = project_onto_l2_linf(g_scaled, l2_bound=0.97 * rofl_l2, linf_bound=0.97 * rofl_linf)

    elif attack_name == "A7_BoostedVOT":
        rule = deployed_rule(vot_state)
        scale_factor = max(3.5, float(len(honest_updates) + len(byz_indices)) / len(byz_indices))
        for bi in byz_indices:
            X_loc, y_loc = utility_data[bi]
            g = scale_factor * compute_backdoor_local_update(
                global_model, X_loc, y_loc, local_epochs=3, batch_size=128, lr=0.14, poison_frac=0.85,
                seed=seed + round_idx * 199 + bi, X_triggered=X_triggered)
            g[slice(*layer_slices[-2])] *= 1.8
            g[slice(*layer_slices[-1])] *= 2.5
            crafted[bi] = project_onto_vot_predicate(g, rule, (prev_byz_grads or {}).get(bi), layer_slices, n_iters=22)

    elif attack_name == "A8_InRulePGD":
        rule = deployed_rule(vot_state)
        Xb = np.concatenate([utility_data[b][0] for b in byz_indices])
        yb = np.concatenate([utility_data[b][1] for b in byz_indices])
        trig = X_triggered if X_triggered is not None else apply_fdia_backdoor_trigger(Xb[yb == 1])
        share = len(byz_indices) / (len(byz_indices) + len(honest_updates))
        prev = next((prev_byz_grads[b] for b in byz_indices if b in (prev_byz_grads or {})), None)
        g = optimise_backdoor_in_rule(global_model, mu, share, Xb, yb, trig, rule, prev, layer_slices, seed + round_idx * 263)
        for bi in byz_indices:
            crafted[bi] = g.copy()

    else:
        raise ValueError(f"Unknown attack_name: {attack_name}")

    return crafted
