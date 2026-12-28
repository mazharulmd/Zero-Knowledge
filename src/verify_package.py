"""Final pre-delivery verification: zero-warning py_compile, E2E libsodium crypto, and parallel Val-split check."""
import json
import os
import py_compile
import subprocess
import sys
import warnings

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

# Worker mode for parallel OS-level FL verification trials
if len(sys.argv) == 2 and sys.argv[1].startswith("{"):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.path.insert(0, SRC_DIR)
    from experiment_runner import run_single_fl_trial
    spec = json.loads(sys.argv[1])
    res = run_single_fl_trial(spec)
    print(json.dumps({"attack": spec["attack"], "method": spec["method"], "metrics": res["metrics"]}), flush=True)
    sys.exit(0)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, SRC_DIR)

# 1. Strict zero-warning syntax check on every Python source file
py_files = [
    "grid_datasets.py", "models.py", "attacks.py", "defenses.py",
    "crypto_bench.py", "experiment_runner.py", "generate_figures.py",
    "export_tables.py", "build_manuscript.py", "verify_package.py",
]
warnings.simplefilter("error")
for fn in py_files:
    py_compile.compile(os.path.join(SRC_DIR, fn), doraise=True)
warnings.resetwarnings()
print(f"[1/3] Strict zero-warning compile PASSED for all {len(py_files)} Python modules!", flush=True)

# 2. Verify E2E real libsodium cryptography
from crypto_bench import verify_end_to_end_protocol_correctness
e2e = verify_end_to_end_protocol_correctness(K=12, dim=128)
assert all([
    e2e["ipa_256_valid"], e2e["ipa_256_tamper_rejected"],
    e2e["vp_secagg_25pct_dropout_exact_sum"], e2e["ofpa_honest_bilateral_pass"],
    e2e["ofpa_split_input_detected"], e2e["ofpa_exact_culprit_convicted"],
]), f"Crypto assertion failed: {e2e}"
print(f"[2/3] Real libsodium Ed25519 E2E crypto PASSED! (IPA={e2e['ipa_256_proof_bytes']}B, dropout=OK, OFPA_conviction=OK)", flush=True)

# 3. Verify Local-SGD Val Split calibration across Clean, A1, A5, and A6 (parallel OS workers, seed=42)
print("[3/3] Running parallel Val-split verification (Clean, A1, A5, A6 | seed=42, 20 rounds)...", flush=True)
specs = [
    ("None",               0.00, "FedAvg"),
    ("None",               0.00, "VeriGrid-FL"),
    ("A1_LabelFlip",       0.25, "RoFL"),
    ("A1_LabelFlip",       0.25, "VeriGrid-FL"),
    ("A5_NormBoundedFDIA", 0.25, "RoFL"),
    ("A5_NormBoundedFDIA", 0.25, "VeriGrid-FL"),
    ("A6_AdaptiveVOT",     0.25, "RoFL"),
    ("A6_AdaptiveVOT",     0.25, "VeriGrid-FL"),
]
procs = []
for atk, bf, m in specs:
    task = {
        "group": "verify", "bench_name": "IEEE39-FDIA", "method": m, "attack": atk,
        "byz_frac": bf, "dirichlet_alpha": 0.3, "n_utilities": 20, "n_rounds": 20,
        "seed": 42, "eval_split": "val",
    }
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), json.dumps(task)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env))

results = {}
for p in procs:
    out, _ = p.communicate()
    assert p.returncode == 0, f"Worker failed:\n{out}"
    line = [l for l in out.strip().splitlines() if l.startswith("{")][-1]
    obj = json.loads(line)
    mm = obj["metrics"]
    results[(obj["attack"], obj["method"])] = mm
    fnr = 1.0 - mm["recall"]
    print(f"  {obj['attack']:18s} | {obj['method']:12s} | F1={mm['macro_f1']*100:5.2f}% | Rec={mm['recall']*100:5.2f}% | "
          f"ASR={mm['asr']*100:5.2f}% | netBD={(mm['asr']-fnr)*100:+5.2f}% | FPR={mm['fpr']*100:4.2f}% | "
          f"FRR={mm['benign_frr']*100:4.1f}% | ByzAcc={mm['byz_accept_rate']*100:5.1f}%", flush=True)

# Scientific sanity assertions (strictly on validation split!)
assert results[("None", "FedAvg")]["asr"] < 0.15, "Clean ASR too high — trigger is destructive!"
assert results[("A1_LabelFlip", "VeriGrid-FL")]["macro_f1"] > 0.85, "VeriGrid-FL failed on A1_LabelFlip!"
assert results[("A5_NormBoundedFDIA", "RoFL")]["asr"] - results[("A5_NormBoundedFDIA", "VeriGrid-FL")]["asr"] > 0.35, "Insufficient A5 ASR separation vs RoFL!"
assert results[("A5_NormBoundedFDIA", "VeriGrid-FL")]["byz_accept_rate"] < 0.05, "A5 ByzAcc too high!"
assert results[("A6_AdaptiveVOT", "RoFL")]["asr"] - results[("A6_AdaptiveVOT", "VeriGrid-FL")]["asr"] > 0.15, "Insufficient A6 ASR compression vs RoFL!"
print("[PASS] ALL PRE-DELIVERY SCIENTIFIC & CRYPTOGRAPHIC ASSERTIONS PASSED!", flush=True)
