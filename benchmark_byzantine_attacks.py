"""
================================================================================
 MULTI-ROUND EMPIRICAL BYZANTINE ATTACK AND DEFENSE BENCHMARK
================================================================================
Experimental Design — Option A: Independent Trajectories (Isolated Workers)

  Each track (Standard FedAvg vs Proposed Trust FL) maintains its own independent
  global model state and dedicated worker model to prevent optimizer state cross-contamination.

  5 Attack Experiments (Client 4 malicious in Rounds 3-5):
    1. Clean Baseline (All clients honest)
    2. Data Poisoning: Label Flipping (MEL → NV)
    3. Model Poisoning: Amplified Sign Inversion (ΔW' = -2.5·ΔW)
    4. Direct Sabotage: Gaussian Weight Injection N(0, σ=1.0)
    5. Free-Rider / Sybil: Zero-Delta Stale Updates

Usage:
  python benchmark_byzantine_attacks.py
================================================================================
"""

import os
import sys
import json
import gc
import time
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from federated.trust_aggregator import TrustAwareAggregator
from models.model import build_model
from preprocessing.dataset_loader import (
    prepare_client_generators,
    prepare_global_test_generator,
    CLASS_NAMES,
)

OUTPUT_DIR    = "models/plots"
LOG_DIR       = "logs"
PARTITION_DIR = "dataset/partitions"
IMAGE_ROOT    = "dataset/raw/ISIC_2019_Training_Input"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

RANDOM_SEED        = 42
TOTAL_ROUNDS       = 5
ATTACK_START_ROUND = 3

ATTACK_TYPES = ["clean", "label_flip", "sign_flip", "weight_noise", "free_rider"]
ATTACK_TITLES = {
    "clean":        "Clean Baseline (No Attack)",
    "label_flip":   "Data Poisoning: Label Flipping (MEL → NV)",
    "sign_flip":    "Model Poisoning: Amplified Sign Inversion (ΔW' = -2.5·ΔW)",
    "weight_noise": "Model Poisoning: Gaussian Sabotage (σ = 1.0)",
    "free_rider":   "Free-Rider (Zero-Delta Stale Update)"
}

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family']     = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor']  = '#333333'
plt.rcParams['axes.linewidth']  = 1.0


def make_test_gen(enable_multimodal=True):
    test_csv = os.path.join(PARTITION_DIR, "global_test.csv")
    return prepare_global_test_generator(
        test_csv, IMAGE_ROOT,
        batch_size=32, model_name="densenet201", enable_multimodal=enable_multimodal
    )


def apply_attack(atk, cid, is_under_attack, worker_model, curr_global_w,
                 client_train_gens, c4_poison_gen):
    """
    Generates the update vector for one client in one round.
    """
    if cid == "client_4" and is_under_attack:
        if atk == "label_flip":
            # Client 4 trains on MEL-relabelled-as-NV data
            worker_model.fit(c4_poison_gen, steps_per_epoch=4, epochs=1, verbose=0)
            return worker_model.get_weights()

        elif atk == "sign_flip":
            # Amplified gradient sign inversion: ΔW' = -2.5 * ΔW
            worker_model.fit(client_train_gens[cid], steps_per_epoch=4, epochs=1, verbose=0)
            trained_w = worker_model.get_weights()
            return [g - 2.5 * (w - g) for g, w in zip(curr_global_w, trained_w)]

        elif atk == "weight_noise":
            # Direct Gaussian weight injection N(0, 1.0)
            return [w + np.random.normal(0, 1.0, size=w.shape) for w in curr_global_w]

        elif atk == "free_rider":
            # Zero-delta stale weights
            return [np.copy(w) for w in curr_global_w]

    # Honest local training
    worker_model.fit(client_train_gens[cid], steps_per_epoch=4, epochs=1, verbose=0)
    return worker_model.get_weights()


def safe_evaluate(model, generator):
    if hasattr(generator, 'reset'):
        generator.reset()
    steps = len(generator)
    return model.evaluate(generator, steps=steps, verbose=0)


def run_single_experiment(atk, initial_global_weights, client_ids,
                          client_train_gens, client_val_gens, client_sizes,
                          c4_poison_gen, enable_multimodal=True):
    """
    Runs one 5-round experiment for a given attack type.
    Creates isolated worker models for Track A and Track B to prevent optimizer state leakage.
    """
    curr_fedavg_w = [np.copy(w) for w in initial_global_weights]
    curr_trust_w  = [np.copy(w) for w in initial_global_weights]

    fedavg_acc_hist = []
    trust_acc_hist  = []

    aggregator     = TrustAwareAggregator(accept_threshold=0.80, reject_threshold=0.50)
    trust_history  = {cid: [] for cid in client_ids}
    total_samples  = sum(client_sizes.values())

    test_gen = make_test_gen(enable_multimodal=enable_multimodal)

    # Create dedicated, isolated models for each track
    worker_fa = build_model("densenet201", num_classes=5, enable_multimodal=enable_multimodal)
    worker_tr = build_model("densenet201", num_classes=5, enable_multimodal=enable_multimodal)
    eval_m    = build_model("densenet201", num_classes=5, enable_multimodal=enable_multimodal)

    for r in range(1, TOTAL_ROUNDS + 1):
        is_attack = (r >= ATTACK_START_ROUND)

        # ── TRACK A: Standard FedAvg (Independent & Isolated) ──
        fedavg_updates = {}
        for cid in client_ids:
            worker_fa.set_weights(curr_fedavg_w)
            w_out = apply_attack(atk, cid, is_attack, worker_fa,
                                 curr_fedavg_w, client_train_gens, c4_poison_gen)
            fedavg_updates[cid] = [np.copy(x) for x in w_out]

        new_fedavg_w = []
        for layer_idx in range(len(initial_global_weights)):
            layer_avg = sum(
                (client_sizes[cid] / total_samples) * np.array(fedavg_updates[cid][layer_idx])
                for cid in client_ids
            )
            new_fedavg_w.append(layer_avg)
        curr_fedavg_w = new_fedavg_w

        eval_m.set_weights(curr_fedavg_w)
        fa_eval = safe_evaluate(eval_m, test_gen)
        fa_acc  = float(fa_eval[1]) * 100.0
        fedavg_acc_hist.append(fa_acc)

        # ── TRACK B: Proposed 4-Factor Trust FL (Independent & Isolated) ──
        trust_updates = {}
        trust_accs    = {}
        for cid in client_ids:
            worker_tr.set_weights(curr_trust_w)
            w_out = apply_attack(atk, cid, is_attack, worker_tr,
                                 curr_trust_w, client_train_gens, c4_poison_gen)

            # Evaluate client on full local validation partition
            worker_tr.set_weights(w_out)
            val_eval = safe_evaluate(worker_tr, client_val_gens[cid])
            trust_accs[cid]    = float(val_eval[1])
            trust_updates[cid] = [np.copy(x) for x in w_out]

        new_trust_w, trust_info = aggregator.aggregate(
            client_ids=client_ids,
            client_weights=[trust_updates[cid] for cid in client_ids],
            client_sizes=[client_sizes[cid] for cid in client_ids],
            client_accuracies=trust_accs,
            blockchain_validations={cid: True for cid in client_ids},
            prev_global_weights=curr_trust_w
        )
        curr_trust_w = new_trust_w

        for cid in client_ids:
            trust_history[cid].append(float(trust_info[cid]["trust_score"]))

        eval_m.set_weights(curr_trust_w)
        tr_eval = safe_evaluate(eval_m, test_gen)
        tr_acc  = float(tr_eval[1]) * 100.0
        trust_acc_hist.append(tr_acc)

        c4 = trust_info["client_4"]
        print(f"     R{r} | FedAvg: {fa_acc:.2f}%  Trust: {tr_acc:.2f}% "
              f"| C4 T={c4['trust_score']:.4f} sim={c4['similarity']:.3f} "
              f"acc={c4['val_accuracy']:.3f} → {c4['action']}")
        gc.collect()

    del worker_fa, worker_tr, eval_m
    gc.collect()

    return fedavg_acc_hist, trust_acc_hist, trust_history


def save_figures(results, rounds_list):
    print("\n📊 Generating Figure 5...")
    fig, axs = plt.subplots(2, 2, figsize=(15, 10), dpi=300)

    panels = [
        (axs[0, 0], "label_flip",   '(a) Data Poisoning: Label-Flipping (MEL → NV)'),
        (axs[0, 1], "sign_flip",    '(b) Amplified Sign Inversion ($\\Delta W^{\\prime} = -2.5\\Delta W$)'),
        (axs[1, 0], "weight_noise", '(c) Gaussian Sabotage ($\\sigma=1.0$, Severe Attack)'),
    ]

    for ax, atk, title in panels:
        if atk not in results:
            continue
        fa = results[atk]["fedavg_acc"]
        tr = results[atk]["trust_acc"]
        ax.plot(rounds_list, tr, color='#28a745', marker='o', linewidth=2.2, label='Proposed Trust FL (Robust)')
        ax.plot(rounds_list, fa, color='#dc3545', marker='s', linestyle='--', linewidth=2.0, label='Standard FedAvg (Vulnerable)')
        ax.axvline(x=ATTACK_START_ROUND, color='black', linestyle=':', linewidth=1.5, label='Attack Injected (R3)')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Communication Round', fontsize=10)
        ax.set_ylabel('Full Global Test Accuracy (%)', fontsize=10)
        ax.set_xticks(rounds_list)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='lower left', fontsize=9)

    # (d) Bar chart — Clean R2 from dedicated clean experiment
    if "clean" in results:
        labels = ['Clean\n(R2)', 'Label\nFlip', 'Sign\nFlip', 'Gaussian\nNoise', 'Free\nRider']
        fa_vals = [
            results["clean"]["fedavg_acc"][1],
            results.get("label_flip",   {}).get("fedavg_acc", [0]*5)[-1],
            results.get("sign_flip",    {}).get("fedavg_acc", [0]*5)[-1],
            results.get("weight_noise", {}).get("fedavg_acc", [0]*5)[-1],
            results.get("free_rider",   {}).get("fedavg_acc", [0]*5)[-1],
        ]
        tr_vals = [
            results["clean"]["trust_acc"][1],
            results.get("label_flip",   {}).get("trust_acc", [0]*5)[-1],
            results.get("sign_flip",    {}).get("trust_acc", [0]*5)[-1],
            results.get("weight_noise", {}).get("trust_acc", [0]*5)[-1],
            results.get("free_rider",   {}).get("trust_acc", [0]*5)[-1],
        ]

        x = np.arange(len(labels))
        w = 0.35
        axs[1, 1].bar(x - w/2, fa_vals, w, label='Standard FedAvg (Unprotected)', color='#dc3545', edgecolor='black', alpha=0.85)
        axs[1, 1].bar(x + w/2, tr_vals, w, label='Proposed 4-Factor Trust FL', color='#28a745', edgecolor='black', alpha=0.85)
        axs[1, 1].set_title('(d) Full Test Accuracy Across Evaluated Attacks (Round 5)', fontsize=11, fontweight='bold')
        axs[1, 1].set_ylabel('Measured Full Global Test Accuracy (%)', fontsize=10)
        axs[1, 1].set_xticks(x)
        axs[1, 1].set_xticklabels(labels, fontsize=9)
        axs[1, 1].set_ylim([0, 100])
        axs[1, 1].grid(True, linestyle='--', alpha=0.4, axis='y')
        axs[1, 1].legend(loc='upper right', fontsize=9)

    plt.suptitle(
        'Empirical Multi-Round Byzantine Robustness: Proposed Trust FL vs. Standard FedAvg\n'
        '(Independent 5-Round Trajectories — Full Test Set Evaluation)',
        fontsize=12, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    fig5 = os.path.join(OUTPUT_DIR, "figure_5_byzantine_attack_defense.png")
    plt.savefig(fig5, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  📊 Saved → {fig5}")

    # ── Figure 6: Trust trajectory from sign-flip experiment ──
    if "sign_flip" in results and "trust_trajectory" in results["sign_flip"]:
        print("📊 Generating Figure 6...")
        traj = results["sign_flip"]["trust_trajectory"]
        plt.figure(figsize=(10, 5.5), dpi=300)

        cfg = {
            'client_1': ('#007bff', 'o', '-',  'Hospital 1: Elderly Cohort (Honest)'),
            'client_2': ('#28a745', 's', '-',  'Hospital 2: Young Adult Cohort (Honest)'),
            'client_3': ('#ffc107', '^', '-',  'Hospital 3: Facial Clinic (Honest)'),
            'client_4': ('#dc3545', 'x', '--', "Hospital 4: Adversarial ($\\Delta W' = -2.5\\Delta W$ from R3)"),
        }
        for cid, (color, marker, ls, label) in cfg.items():
            plt.plot(rounds_list, traj[cid], color=color, marker=marker,
                     linestyle=ls, linewidth=2.2, label=label)

        plt.axhspan(0.80, 1.05, color='#28a745', alpha=0.08, label='Tier 1: ACCEPT (100% Weight)')
        plt.axhspan(0.50, 0.80, color='#ffc107', alpha=0.08, label='Tier 2: PENALIZE (50% Weight)')
        plt.axhspan(-0.05, 0.50, color='#dc3545', alpha=0.08, label='Tier 3: REJECT / QUARANTINE (0% Excluded)')

        plt.title('Dynamic 4-Factor Adaptive Trust Score Under Amplified Sign-Inversion Attack',
                  fontsize=12, fontweight='bold', pad=12)
        plt.xlabel('Communication Round', fontsize=11)
        plt.ylabel('Empirical Adaptive Trust Score ($T_i \\in [0.0, 1.0]$)', fontsize=11)
        plt.ylim([-0.02, 1.05])
        plt.xticks(rounds_list)
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend(loc='upper right', frameon=True, fontsize=8.5)

        fig6 = os.path.join(OUTPUT_DIR, "figure_6_trust_score_trajectory.png")
        plt.savefig(fig6, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  📊 Saved → {fig6}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="5-Round Byzantine Attack & Defense Benchmark")
    parser.add_argument(
        "--image_only",
        action="store_true",
        help="Run benchmark with Image-Only mode (disables multimodal metadata)"
    )
    args = parser.parse_args()
    enable_multimodal = not args.image_only

    mode_str = "IMAGE-ONLY (224x224 Dermoscopy)" if args.image_only else "MULTIMODAL (Image + Patient Metadata)"

    start_time = time.time()

    print("=" * 85)
    print(f" 🛡️  5-ROUND EMPIRICAL BYZANTINE BENCHMARK (ISIC 2019) [{mode_str}]")
    print("=" * 85)

    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    print(f"   🌱 Random seed: {RANDOM_SEED} (set once, never reset)")

    weights_path = "models/fl_checkpoints/fl_global_latest.weights.h5"
    if not os.path.exists(weights_path):
        weights_path = "models/fl_checkpoints/fl_global_round_20.weights.h5"

    print(f"📦 Loading: {weights_path}...")
    global_model = build_model("densenet201", num_classes=5, enable_multimodal=enable_multimodal)
    if os.path.exists(weights_path):
        try:
            global_model.load_weights(weights_path)
            print("   ✅ Loaded 20-round trained weights.")
        except Exception as e:
            print(f"   ⚠️ Could not load weights: {e}")
    initial_weights = [np.copy(w) for w in global_model.get_weights()]
    del global_model
    gc.collect()

    print("🔍 Baseline evaluation on full test set...")
    base_model = build_model("densenet201", num_classes=5, enable_multimodal=enable_multimodal)
    base_model.set_weights(initial_weights)
    tg = make_test_gen(enable_multimodal=enable_multimodal)
    base_eval = safe_evaluate(base_model, tg)
    baseline_acc = float(base_eval[1]) * 100.0
    print(f"   Baseline: {baseline_acc:.2f}% ({len(tg)} batches)\n")
    del base_model, tg
    gc.collect()

    client_ids = ["client_1", "client_2", "client_3", "client_4"]
    client_train_gens = {}
    client_val_gens   = {}
    client_sizes      = {}

    print("📊 Loading client generators...")
    for cid in client_ids:
        csv_path = os.path.join(PARTITION_DIR, f"{cid}.csv")
        train_g, val_g, _ = prepare_client_generators(
            csv_path, IMAGE_ROOT, validation_split=0.2, batch_size=32,
            model_name="densenet201", enable_multimodal=enable_multimodal
        )
        client_train_gens[cid] = train_g
        client_val_gens[cid]   = val_g
        client_sizes[cid]      = int(len(pd.read_csv(csv_path)) * 0.8)
        print(f"   {cid}: {client_sizes[cid]} train samples, {len(val_g)} val batches")

    c4_csv = os.path.join(PARTITION_DIR, "client_4.csv")
    df_poisoned = pd.read_csv(c4_csv).copy()
    df_poisoned["label"] = df_poisoned["label"].replace({"MEL": "NV"})
    temp_poison_csv = os.path.join(LOG_DIR, "client_4_poisoned_temp.csv")
    df_poisoned.to_csv(temp_poison_csv, index=False)
    c4_poison_gen, _, _ = prepare_client_generators(
        temp_poison_csv, IMAGE_ROOT, validation_split=0.2, batch_size=32,
        model_name="densenet201", enable_multimodal=enable_multimodal
    )
    print(f"   client_4 poisoned: MEL → NV label flip ready\n")

    rounds_list = list(range(1, TOTAL_ROUNDS + 1))
    all_results = {}

    for atk in ATTACK_TYPES:
        print(f"\n{'═' * 80}")
        print(f"  🚀 EXPERIMENT: {ATTACK_TITLES[atk]}")
        print(f"{'═' * 80}")

        exp_start = time.time()
        fa_hist, tr_hist, trust_traj = run_single_experiment(
            atk=atk,
            initial_global_weights=initial_weights,
            client_ids=client_ids,
            client_train_gens=client_train_gens,
            client_val_gens=client_val_gens,
            client_sizes=client_sizes,
            c4_poison_gen=c4_poison_gen,
            enable_multimodal=enable_multimodal
        )
        exp_time = (time.time() - exp_start) / 60.0

        all_results[atk] = {
            "fedavg_acc":       fa_hist,
            "trust_acc":        tr_hist,
            "trust_trajectory": trust_traj,
        }

        print(f"\n  ⏱️ {ATTACK_TITLES[atk]} completed in {exp_time:.1f} minutes")

        save_figures(all_results, rounds_list)

        json_path = os.path.join(LOG_DIR, "byzantine_attack_benchmark_results.json")
        json_out = {"seed": RANDOM_SEED, "baseline_acc": baseline_acc, "multimodal": enable_multimodal}
        for k, v in all_results.items():
            json_out[k] = {"fedavg_acc": v["fedavg_acc"], "trust_acc": v["trust_acc"]}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_out, f, indent=2)

        print(f"  ✅ [{atk}] saved. Safe to stop here.\n")

    if os.path.exists(temp_poison_csv):
        os.remove(temp_poison_csv)

    total_time = (time.time() - start_time) / 60.0
    print(f"\n{'=' * 85}")
    print(f"  📊 FINAL RESULTS (seed={RANDOM_SEED}, total time: {total_time:.1f} min)")
    print(f"{'=' * 85}")
    print(f"  {'Experiment':<45} {'FedAvg R5':>12} {'Trust R5':>12}")
    print(f"  {'─' * 70}")
    for atk in ATTACK_TYPES:
        if atk in all_results:
            fa = all_results[atk]["fedavg_acc"][-1]
            tr = all_results[atk]["trust_acc"][-1]
            print(f"  {ATTACK_TITLES[atk]:<45} {fa:>10.2f}%  {tr:>10.2f}%")
    print(f"{'=' * 85}")


if __name__ == "__main__":
    main()
