"""
Federated Aggregation & Byzantine-Robust Defenses (8 SOTA Methods + VeriGrid-FL Ablations).

Baselines:
  1. FedAvg      : Standard averaging (McMahan et al., AISTATS 2017)
  2. Multi-Krum  : Pairwise Euclidean distance outlier filtering (Blanchard et al., NeurIPS 2017)
  3. TrimmedMean : Coordinate-wise alpha-trimmed mean (Yin et al., ICML 2018)
  4. FLTrust     : Server-root cosine trust weighting (Cao et al., NDSS 2021)
  5. FLAD        : Gradient feature anomaly detection (Tang et al., IEEE TDSC 2025)
  6. RoFL        : ZKP static L2 & Linf norm validation + 12-bit quantization (Lycklama et al., S&P 2023)
  7. ShieldFL    : Two-server encrypted cosine Byzantine-tolerant aggregation (Ma et al., TIFS 2022)
  8. VeriGrid-FL : Proposed Dual-Constraint Verifiable Optimization Trajectory (P_VOT: C1 + C2a +
                   C2b + C3 + Physics-Informed Reference Anchor + 12-bit quantization)

Ablation Variants:
  - VeriGrid_C1Only   : C1 adaptive layer-wise + Linf norm envelope only
  - VeriGrid_C1C2a    : C1 + Physics-Anchored directional cone (no top-r subspace, no temporal)
  - VeriGrid_C1C2     : C1 + C2a + C2b (no C3 inter-round temporal smoothness)
  - VeriGrid_NoPhys   : Full P_VOT without IEEE-14 Physics Anchor (pure momentum — tests cold-start)

Project-then-prove (client_projection != "none"): honest utilities move their update into the public rule before
committing to it, so an honest update is never rejected.
  - VeriGrid-PTP      : full predicate at a tighter radius, honest clients project onto it
  - NormClip          : global L2 + Linf bound only, honest clients clip. The main rival, tuned with equal effort.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from models import stochastic_fixed_point_quantize


@dataclass
class DefenseConfig:
    method: str = "VeriGrid-FL"
    # VeriGrid-FL hyperparameters (calibrated strictly on validation split via Local SGD)
    kappa_layers: Tuple[float, ...] = (1.58, 1.58, 1.72, 1.78)  # tight per-layer envelope around single-utility scale
    kappa_global: float = 1.62     # global L2 envelope multiplier around single-utility scale
    kappa_inf: float = 2.5
    tau_cos: float = 0.00          # non-opposing physics-anchored half-space cone (<v_ref, g_i> >= 0)
    gamma_sub: float = 0.14        # minimum fraction of energy inside top-r physics-anchored trajectory subspace
    subspace_rank: int = 6         # r in [4..8] (low-rank physical AC-FDIA + trajectory subspace)
    subspace_window: int = 10      # W past global updates
    eta_temp: float = 2.40         # temporal smoothness multiplier delta_t (>= sqrt(2) * kappa_global)
    alpha_max: float = 0.45        # retain >=55% public IEEE-14 physical tether to prevent adaptive momentum hijack
    beta_mom: float = 0.50         # global EMA momentum decay (responsive to basin curvature)
    quant_bits: int = 12           # fixed-point quantization precision for Bulletproofs
    # Toggle flags for ablation experiments
    use_c1: bool = True
    use_c2a: bool = True
    use_c2b: bool = True
    use_c3: bool = True
    use_physics_anchor: bool = True
    use_quantization: bool = True
    client_projection: str = "none"  # "none", "clip" (L2/Linf ball) or "project" (whole active predicate)

    def set_radius(self, kappa: float) -> None:
        """Scale the global bound to kappa and the per-layer bounds in proportion."""
        self.kappa_layers = tuple(k * kappa / self.kappa_global for k in self.kappa_layers)
        self.kappa_global = kappa


def enforces_predicate(method: str) -> bool:
    """True for rules checked through P_VOT or a subset of it."""
    return method.startswith("VeriGrid") or method == "NormClip"


@dataclass
class AggregationResult:
    global_update: np.ndarray
    accepted_mask: np.ndarray      # bool array (K,) indicating which utilities passed / got positive weight
    rejection_reasons: Dict[int, List[str]] = field(default_factory=dict)
    vot_state: Optional[Dict] = None


class AggregatorState:
    """Maintains public round-to-round state on the Bulletin Board (zero private utility info)."""

    def __init__(self, d: int, layer_slices: List[Tuple[int, int]], cfg: DefenseConfig):
        self.d = d
        self.layer_slices = layer_slices
        self.cfg = cfg
        self.round_idx = 0
        self.momentum = np.zeros(d, dtype=np.float64)
        self.global_history: List[np.ndarray] = []
        self.ema_layer_norms: Optional[np.ndarray] = None
        self.ema_global_norm: Optional[float] = None
        self.ema_linf: Optional[float] = None
        self.init_rofl_l2: Optional[float] = None
        self.init_rofl_linf: Optional[float] = None
        self.last_phys_layer_norms: Optional[np.ndarray] = None
        self.last_phys_linf: Optional[float] = None
        self.prev_accepted_grads: Dict[int, np.ndarray] = {}  # models homomorphic C_i^(t-1) state

    def prepare_public_round_state(
        self,
        g_phys: Optional[np.ndarray],
        g_phys_shards: Optional[List[np.ndarray]] = None,
    ) -> Dict:
        """
        Deterministically construct public round-t trajectory predicate parameters
        (v_ref^(t), U_r^(t-1), adaptive B_{t,l}, B_{t,inf}, delta_t).
        All inputs are strictly public (previous global updates + multi-regime open IEEE-14 calibration).
        """
        t = self.round_idx + 1
        cfg = self.cfg

        # 1. Compute Physics-Informed Reference Anchor v_ref^(t)
        has_mom = np.linalg.norm(self.momentum) > 1e-10
        has_phys = (g_phys is not None) and (np.linalg.norm(g_phys) > 1e-10) and cfg.use_physics_anchor

        if has_phys and has_mom:
            # Smoothly ramp momentum weight from 0 (round 1) up to alpha_max, preserving fresh g_phys tracking
            alpha_t = min(cfg.alpha_max, 0.10 * (t - 1))
            u_m = self.momentum / np.linalg.norm(self.momentum)
            u_p = g_phys.astype(np.float64) / np.linalg.norm(g_phys)
            v_comb = alpha_t * u_m + (1.0 - alpha_t) * u_p
            v_ref = v_comb / max(np.linalg.norm(v_comb), 1e-12)
        elif has_phys:
            v_ref = g_phys.astype(np.float64) / np.linalg.norm(g_phys)
        elif has_mom:
            v_ref = self.momentum / np.linalg.norm(self.momentum)
        else:
            v_ref = np.ones(self.d, dtype=np.float64) / np.sqrt(self.d)

        # 2. Construct Top-r Orthonormal Trajectory Subspace U_r^(t) via Thin SVD
        # Anchored by multi-regime public IEEE-14 calibration gradients (active from Round 1!)
        # blended with recent verified global updates so adaptive poisoning cannot hijack U_r.
        cols: List[np.ndarray] = []
        if has_phys:
            if g_phys_shards is not None and len(g_phys_shards) > 0:
                for gs in g_phys_shards:
                    gn = np.linalg.norm(gs)
                    if gn > 1e-12:
                        cols.append(1.25 * (gs.astype(np.float64) / gn))
            else:
                cols.append(1.25 * (g_phys.astype(np.float64) / max(np.linalg.norm(g_phys), 1e-12)))
        for h_vec in self.global_history[-cfg.subspace_window :]:
            hn = np.linalg.norm(h_vec)
            if hn > 1e-12:
                cols.append(0.85 * (h_vec / hn))
        if has_mom:
            cols.append(self.momentum / np.linalg.norm(self.momentum))

        U_r = None
        if cfg.use_c2b and len(cols) >= 3:
            M = np.stack(cols, axis=1)  # (d, m)
            u_mat, s_vals, _ = np.linalg.svd(M, full_matrices=False)
            eff_r = min(cfg.subspace_rank, int(np.sum(s_vals > 1e-6)))
            if eff_r >= 2:
                U_r = u_mat[:, :eff_r].astype(np.float64)

        # 3. Compute Adaptive Per-Layer Bounds B_{t,l}, Coordinate Bound B_{t,inf}, and Temporal delta_t
        # Single-utility regime shards from public IEEE-14 match real honest client norm scale 1:1
        if has_phys:
            if g_phys_shards is not None and len(g_phys_shards) > 0:
                shard_lns = np.array([
                    [max(np.linalg.norm(gs.astype(np.float64)[s:e]), 1e-3) for s, e in self.layer_slices]
                    for gs in g_phys_shards
                ], dtype=np.float64)
                self.last_phys_layer_norms = np.median(shard_lns, axis=0)
                self.last_phys_linf = max(float(np.median([np.max(np.abs(gs)) for gs in g_phys_shards])), 0.025)
            else:
                phys_arr = g_phys.astype(np.float64)
                self.last_phys_layer_norms = np.array(
                    [max(np.linalg.norm(phys_arr[s:e]), 1e-3) for s, e in self.layer_slices], dtype=np.float64
                )
                self.last_phys_linf = max(float(np.max(np.abs(phys_arr))), 0.025)
        else:
            self.last_phys_layer_norms = None
            self.last_phys_linf = None

        if self.ema_layer_norms is None:
            if self.last_phys_layer_norms is not None:
                init_ln = self.last_phys_layer_norms * 1.10
                init_linf = max(self.last_phys_linf * 1.25, 0.03)
            else:
                ref_init = g_phys.astype(np.float64) if (g_phys is not None and np.linalg.norm(g_phys) > 1e-8) else np.full(self.d, 0.01)
                init_ln = np.array([max(np.linalg.norm(ref_init[s:e]), 1e-3) for s, e in self.layer_slices], dtype=np.float64)
                init_linf = max(float(np.max(np.abs(ref_init))) * 1.35, 0.03)
            self.ema_layer_norms = init_ln
            self.ema_global_norm = float(np.linalg.norm(self.ema_layer_norms))
            self.ema_linf = init_linf
            # Static RoFL round-1 calibration bounds (Lycklama et al., IEEE S&P 2023)
            self.init_rofl_l2 = float(1.90 * self.ema_global_norm)
            self.init_rofl_linf = float(max(2.80 * self.ema_linf, 0.04))

        eff_ln = (
            np.maximum(self.ema_layer_norms, self.last_phys_layer_norms)
            if self.last_phys_layer_norms is not None
            else self.ema_layer_norms
        )
        eff_global = float(max(np.linalg.norm(eff_ln), 1e-3))
        eff_linf = max(self.ema_linf, self.last_phys_linf) if self.last_phys_linf is not None else self.ema_linf

        kappas = cfg.kappa_layers if len(cfg.kappa_layers) == len(self.layer_slices) else tuple([1.70] * len(self.layer_slices))
        B_layers = [float(k * ln) for k, ln in zip(kappas, eff_ln)]
        B_global = float(cfg.kappa_global * eff_global)
        B_inf = float(max(cfg.kappa_inf * eff_linf, 0.025))
        delta_t = float(cfg.eta_temp * eff_global)

        # Relax cone slightly in round 1 if no physics anchor is enabled
        tau_eff = cfg.tau_cos if (has_phys or t > 1) else -1.0

        return {
            "round": t,
            "v_ref": v_ref,
            "U_r": U_r,
            "B_layers": B_layers,
            "B_global": B_global,
            "B_inf": B_inf,
            "B_rofl_l2": float(self.init_rofl_l2),
            "B_rofl_linf": float(self.init_rofl_linf),
            "tau_cos": tau_eff,
            "gamma_sub": cfg.gamma_sub if U_r is not None else 0.0,
            "delta_t": delta_t,
            "use_c1": cfg.use_c1,
            "use_c2a": cfg.use_c2a,
            "use_c2b": cfg.use_c2b,
            "use_c3": cfg.use_c3,
            "method": cfg.method,
        }

    def update_after_round(self, global_update: np.ndarray, accepted_grads: Dict[int, np.ndarray]) -> None:
        """Update public EMA trajectory trackers after verified global aggregation."""
        g_bar = global_update.astype(np.float64)
        self.round_idx += 1

        if self.round_idx == 1:
            self.momentum = g_bar.copy()
        else:
            self.momentum = self.cfg.beta_mom * self.momentum + (1.0 - self.cfg.beta_mom) * g_bar
        self.global_history.append(g_bar.copy())

        # Update adaptive public norm EMAs from verified global step + public single-utility scale floor
        # Under non-IID K-utility averaging, individual honest ||g_{i,l}||_2 is ~2.6x ||g_bar_l||_2;
        # combining with public single-utility g_phys norm prevents 1/sqrt(K) averaging collapse.
        cur_ln = np.array([max(np.linalg.norm(g_bar[s:e]), 1e-4) for s, e in self.layer_slices], dtype=np.float64)
        scaled_ln = cur_ln * 2.05
        if self.last_phys_layer_norms is not None:
            scaled_ln = np.maximum(scaled_ln, self.last_phys_layer_norms)
        if self.ema_layer_norms is None:
            self.ema_layer_norms = scaled_ln
        else:
            self.ema_layer_norms = 0.65 * self.ema_layer_norms + 0.35 * scaled_ln
        self.ema_global_norm = float(max(np.linalg.norm(self.ema_layer_norms), 1e-3))
        cur_linf = max(float(np.max(np.abs(g_bar))) * 2.2, 0.025)
        if self.last_phys_linf is not None:
            cur_linf = max(cur_linf, self.last_phys_linf)
        self.ema_linf = 0.65 * self.ema_linf + 0.35 * cur_linf if self.ema_linf is not None else cur_linf

        # Store previous accepted commitments C_i^(t-1) (homomorphic reference for next round's C3)
        for uid, g_vec in accepted_grads.items():
            self.prev_accepted_grads[uid] = g_vec.astype(np.float32).copy()


def aggregate_updates(
    method: str,
    updates: List[np.ndarray],
    n_byz_est: int,
    state: AggregatorState,
    g_phys: Optional[np.ndarray],
    vot_state: Dict,
    rng: np.random.Generator,
) -> AggregationResult:
    """
    Execute the selected aggregation rule over K utility updates.
    Returns global_update, boolean accepted_mask, and diagnostic rejection reasons.
    """
    K = len(updates)
    G = np.stack(updates, axis=0).astype(np.float64)  # (K, d)
    cfg = state.cfg

    # 1. FedAvg (no defense)
    if method == "FedAvg":
        return AggregationResult(
            global_update=G.mean(axis=0).astype(np.float32),
            accepted_mask=np.ones(K, dtype=bool),
            vot_state=vot_state,
        )

    # 2. Multi-Krum (Blanchard et al., NeurIPS 2017)
    if method == "Multi-Krum":
        f = min(n_byz_est, max(1, (K - 3) // 2))
        m = max(1, K - f)
        k_nbr = max(1, K - f - 2)
        # Pairwise squared Euclidean distances
        sq_norms = np.sum(G * G, axis=1, keepdims=True)
        dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (G @ G.T), 0.0)
        scores = np.zeros(K, dtype=np.float64)
        for i in range(K):
            d_sorted = np.sort(dists[i])
            scores[i] = float(np.sum(d_sorted[1 : 1 + k_nbr]))
        chosen = np.argsort(scores)[:m]
        mask = np.zeros(K, dtype=bool)
        mask[chosen] = True
        return AggregationResult(
            global_update=G[chosen].mean(axis=0).astype(np.float32),
            accepted_mask=mask,
            vot_state=vot_state,
        )

    # 3. Coordinate-Wise Trimmed Mean (Yin et al., ICML 2018)
    if method == "TrimmedMean":
        beta = min(n_byz_est, (K - 1) // 2)
        if beta == 0:
            agg = G.mean(axis=0)
        else:
            sorted_G = np.sort(G, axis=0)
            agg = sorted_G[beta : K - beta].mean(axis=0)
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=np.ones(K, dtype=bool),
            vot_state=vot_state,
        )

    # 4. FLTrust (Cao et al., NDSS 2021) — plaintext cosine + magnitude norm vs root g_phys
    if method == "FLTrust":
        ref = g_phys.astype(np.float64) if g_phys is not None else vot_state["v_ref"]
        ref_norm = max(float(np.linalg.norm(ref)), 1e-12)
        weights = np.zeros(K, dtype=np.float64)
        normed = np.zeros_like(G)
        for i in range(K):
            gn = max(float(np.linalg.norm(G[i])), 1e-12)
            cos_sim = float(np.dot(G[i], ref) / (gn * ref_norm))
            weights[i] = max(0.0, cos_sim)
            normed[i] = G[i] * (ref_norm / gn)
        mask = weights > 0.0
        if weights.sum() > 1e-12:
            agg = (weights[:, None] * normed).sum(axis=0) / weights.sum()
        else:
            agg = ref * 0.1
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=mask,
            vot_state=vot_state,
        )

    # 5. FLAD (Tang et al., IEEE TDSC 2025) — plaintext gradient feature anomaly detection
    if method == "FLAD":
        ref = g_phys.astype(np.float64) if g_phys is not None else vot_state["v_ref"]
        ref_norm = max(float(np.linalg.norm(ref)), 1e-12)
        # Extract compact per-client feature vector: [layer norms, layer cosines to ref, global cos, sign agreement]
        feats = []
        for i in range(K):
            fv = []
            gn = max(float(np.linalg.norm(G[i])), 1e-12)
            fv.append(gn)
            fv.append(float(np.dot(G[i], ref) / (gn * ref_norm)))
            fv.append(float(np.mean(np.sign(G[i]) == np.sign(ref))))
            for s, e in state.layer_slices:
                ln = max(float(np.linalg.norm(G[i, s:e])), 1e-12)
                rn = max(float(np.linalg.norm(ref[s:e])), 1e-12)
                fv.append(ln / gn)
                fv.append(float(np.dot(G[i, s:e], ref[s:e]) / (ln * rn)))
            feats.append(fv)
        F_mat = np.asarray(feats, dtype=np.float64)
        med = np.median(F_mat, axis=0)
        mad = np.median(np.abs(F_mat - med), axis=0) + 1e-4
        z_scores = np.abs(F_mat - med) / (1.4826 * mad)
        # Also penalize negative cosine to calibration ref directly
        anom_score = np.mean(z_scores, axis=1) + 2.0 * np.maximum(0.0, -F_mat[:, 1])
        # Reject top outliers above adaptive threshold (median + 2.2 * MAD)
        s_med = float(np.median(anom_score))
        s_mad = float(np.median(np.abs(anom_score - s_med))) + 1e-4
        thresh = s_med + 2.2 * 1.4826 * s_mad
        mask = anom_score <= thresh
        if not np.any(mask):
            mask[np.argmin(anom_score)] = True
        agg = G[mask].mean(axis=0)
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=mask,
            vot_state=vot_state,
        )

    # 6. RoFL (Lycklama et al., IEEE S&P 2023) — ZKP-enforced static L2 & Linf norm validation + quantization
    if method == "RoFL":
        B_l2 = float(vot_state.get("B_rofl_l2", vot_state["B_global"]))
        B_inf = float(vot_state.get("B_rofl_linf", vot_state["B_inf"]))
        accepted_vecs = []
        mask = np.zeros(K, dtype=bool)
        reasons: Dict[int, List[str]] = {}
        for i in range(K):
            q_g, _ = stochastic_fixed_point_quantize(updates[i], bits=cfg.quant_bits, clip_bound=B_inf * 2.0, rng=rng)
            l2_val = float(np.linalg.norm(q_g))
            linf_val = float(np.max(np.abs(q_g)))
            errs = []
            if l2_val > B_l2:
                errs.append("L2")
            if linf_val > B_inf:
                errs.append("Linf")
            if len(errs) == 0:
                mask[i] = True
                accepted_vecs.append(q_g.astype(np.float64))
            else:
                reasons[i] = errs
        if len(accepted_vecs) > 0:
            agg = np.mean(accepted_vecs, axis=0)
        else:
            # Fallback: clip to B_l2 so training does not stall
            clipped = [g * min(1.0, B_l2 / max(float(np.linalg.norm(g)), 1e-12)) for g in G]
            agg = np.mean(clipped, axis=0)
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=mask,
            rejection_reasons=reasons,
            vot_state=vot_state,
        )

    # 7. ShieldFL (Ma et al., IEEE TIFS 2022) — Two-server encrypted cosine Byzantine-tolerant aggregation
    if method == "ShieldFL":
        # Anchor direction: previous global update (or public reference in round 1)
        prev_g = state.global_history[-1] if len(state.global_history) > 0 else (
            g_phys.astype(np.float64) if g_phys is not None else G.mean(axis=0)
        )
        p_norm = max(float(np.linalg.norm(prev_g)), 1e-12)
        # Normalize all updates to unit length for cosine comparison
        norms = np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
        G_unit = G / norms
        cos_to_prev = (G_unit @ prev_g) / p_norm
        # Lowest cosine similarity update identified as poisoned baseline g*
        g_star = G_unit[int(np.argmin(cos_to_prev))]
        # Confidence weight c_i = max(0, 1 - cos(g_i, g*)) * ReLU(cos_to_prev + 0.25)
        cos_to_star = G_unit @ g_star
        conf = np.maximum(0.0, 1.0 - cos_to_star) * np.maximum(0.0, cos_to_prev + 0.15)
        # Normalize magnitudes to median norm to prevent scaling attacks
        med_norm = float(np.median(norms))
        G_scaled = G_unit * np.minimum(norms, 1.5 * med_norm)
        mask = conf > (0.25 * float(np.max(conf) + 1e-12))
        if conf.sum() > 1e-12:
            agg = (conf[:, None] * G_scaled).sum(axis=0) / conf.sum()
        else:
            agg = G_scaled.mean(axis=0)
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=mask,
            vot_state=vot_state,
        )

    # 8. VeriGrid-FL (Proposed) & its Ablation Variants
    if enforces_predicate(method):
        B_layers = vot_state["B_layers"]
        B_inf = float(vot_state["B_inf"])
        v_ref = vot_state["v_ref"]
        tau_cos = float(vot_state["tau_cos"])
        U_r = vot_state["U_r"]
        gamma_sub = float(vot_state["gamma_sub"])
        delta_t = float(vot_state["delta_t"])

        accepted_vecs: List[np.ndarray] = []
        accepted_dict: Dict[int, np.ndarray] = {}
        mask = np.zeros(K, dtype=bool)
        reasons: Dict[int, List[str]] = {}

        for i in range(K):
            if cfg.use_quantization:
                q_g, _ = stochastic_fixed_point_quantize(updates[i], bits=cfg.quant_bits, clip_bound=B_inf * 2.0, rng=rng)
                g_i = q_g.astype(np.float64)
            else:
                g_i = G[i]

            errs: List[str] = []
            tot_sq = float(np.dot(g_i, g_i))
            tot_nrm = np.sqrt(max(tot_sq, 1e-24))

            # C1a + C1b: Coordinate Linf, Global L2, & Adaptive Per-Layer L2^2 Norm Envelope
            if cfg.use_c1:
                if float(np.max(np.abs(g_i))) > B_inf:
                    errs.append("C1a_Linf")
                B_glob = float(vot_state["B_global"])
                if tot_sq > B_glob * B_glob:
                    errs.append("C1b_Global")
                for l_idx, ((s, e), bl) in enumerate(zip(state.layer_slices, B_layers)):
                    ln_sq = float(np.dot(g_i[s:e], g_i[s:e]))
                    if ln_sq > bl * bl:
                        errs.append(f"C1b_L{l_idx}")
                        break

            # C2a: Physics-Anchored Directional Cone (exact quadratic form)
            if cfg.use_c2a and tau_cos > -0.99:
                s_i = float(np.dot(v_ref, g_i))
                if tau_cos >= 0.0:
                    if s_i < 0.0 or (s_i * s_i < (tau_cos * tau_cos) * tot_sq):
                        errs.append("C2a_Cone")
                else:
                    if s_i < 0.0 and (s_i * s_i > (tau_cos * tau_cos) * tot_sq):
                        errs.append("C2a_Cone")

            # C2b: Top-r Trajectory Subspace Energy Alignment (||U_r^T g_i||^2 >= gamma_sub * ||g_i||^2)
            if cfg.use_c2b and U_r is not None and gamma_sub > 0.0:
                proj = U_r.T @ g_i
                proj_sq = float(np.dot(proj, proj))
                if proj_sq < gamma_sub * tot_sq:
                    errs.append("C2b_Subspace")

            # C3: Homomorphic Inter-Round Temporal Smoothness (||g_i^(t) - g_i^(t-1)||^2 <= delta_t^2)
            if cfg.use_c3 and (i in state.prev_accepted_grads):
                diff = g_i - state.prev_accepted_grads[i].astype(np.float64)
                if float(np.dot(diff, diff)) > delta_t * delta_t:
                    errs.append("C3_Temporal")

            if len(errs) == 0:
                mask[i] = True
                accepted_vecs.append(g_i)
                accepted_dict[i] = g_i
            else:
                reasons[i] = errs

        if len(accepted_vecs) > 0:
            agg = np.mean(accepted_vecs, axis=0)
        else:
            # Safe quorum fallback: small physics-anchored step prevents deadlock on pathological rounds
            ref_step = g_phys.astype(np.float64) if (g_phys is not None and cfg.use_physics_anchor) else state.momentum
            agg = 0.25 * ref_step

        state.update_after_round(agg, accepted_dict)
        return AggregationResult(
            global_update=agg.astype(np.float32),
            accepted_mask=mask,
            rejection_reasons=reasons,
            vot_state=vot_state,
        )

    raise ValueError(f"Unknown defense method: {method}")
