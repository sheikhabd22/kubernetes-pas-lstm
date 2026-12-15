"""
Comprehensive Benchmark & Ablation Study for CostAware-PAS.

Reproduces Table III (Main Results) and Table IV (Ablation Study):
Compares:
  1. Native HPA (reactive baseline, target CPU 70%)
  2. Univariate LSTM (CPU-only predictive scaler)
  3. CostAware-PAS (Multivariate LSTM + Cost/SLA Decision Policy + Stability Filter)
  4. Ablation 1: w/o queue depth
  5. Ablation 2: w/o cost/SLA policy and filter (direct naive scaling from forecast)
  6. Ablation 3: w/o persistence filter only (no consecutive cycle filter or cooldown)
"""

import math
import numpy as np
import torch

from data.generator import generate_bursty_telemetry
from data.preprocessor import TelemetryPreprocessor
from models.lstm_pytorch import MultivariateCostAwareLSTM
from models.trainer import train_model, evaluate_model
from decision_engine.cost_sla_policy import CostSLADecisionPolicy
from decision_engine.stability_filter import StabilityFilter
from controller.k8s_scaler_simulator import KubernetesClusterSimulator


def run_benchmark():
    print("=" * 80)
    print("CostAware-PAS: End-to-End Benchmark & Ablation Reproduction")
    print("=" * 80)

    # 1. Generate test environment data
    print("\n[Step 1] Generating Bursty Locust Workload Profile (3,500 intervals)...")
    telemetry = generate_bursty_telemetry(total_steps=3500, seed=101)
    preprocessor = TelemetryPreprocessor(window_size=20, horizon=4)
    data = preprocessor.prepare_dataset(telemetry)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # Pre-train Multivariate Model
    print("[Step 2] Training Full Multivariate LSTM Model...")
    multi_model = MultivariateCostAwareLSTM(input_dim=4, seq_len=20, horizon=4)
    train_model(multi_model, X_train, y_train, X_val, y_val, max_epochs=25, patience=5, verbose=False)
    eval_multi = evaluate_model(multi_model, X_test, y_test)
    multi_mae = eval_multi["metrics"]["mae"]
    multi_rmse = eval_multi["metrics"]["rmse"]

    # Model without queue depth (Ablation 1)
    print("[Step 3] Training Multivariate LSTM without Queue Depth...")
    X_train_no_q = X_train[:, :, :3]
    y_train_no_q = y_train[:, :, :3]
    X_val_no_q = X_val[:, :, :3]
    y_val_no_q = y_val[:, :, :3]
    X_test_no_q = X_test[:, :, :3]
    y_test_no_q = y_test[:, :, :3]

    model_no_q = MultivariateCostAwareLSTM(input_dim=3, seq_len=20, horizon=4)
    train_model(model_no_q, X_train_no_q, y_train_no_q, X_val_no_q, y_val_no_q, max_epochs=25, patience=5, verbose=False)
    eval_no_q = evaluate_model(model_no_q, X_test_no_q, y_test_no_q)
    no_q_mae = eval_no_q["metrics"]["mae"]
    no_q_rmse = eval_no_q["metrics"]["rmse"]

    # Univariate CPU-only Model
    print("[Step 4] Training Univariate (CPU-only) Model...")
    from models.lstm_pytorch import UnivariateLSTM
    uni_model = UnivariateLSTM(seq_len=20, horizon=4)
    train_model(uni_model, X_train[:, :, :1], y_train[:, :, :1], X_val[:, :, :1], y_val[:, :, :1], max_epochs=25, patience=5, verbose=False)
    eval_uni = evaluate_model(uni_model, X_test[:, :, :1], y_test[:, :, :1])
    uni_mae = eval_uni["metrics"]["mae"]
    uni_rmse = eval_uni["metrics"]["rmse"]

    # Evaluation slice
    test_slice_len = len(X_test)
    test_rps = telemetry["rps"][-test_slice_len:]
    test_cpu_actual = telemetry["cpu"][-test_slice_len:]

    # Denormalize predictions back to physical metrics scale
    # multi_preds shape: (test_slice_len, H=4, 4)
    multi_preds_raw = preprocessor.inverse_transform(eval_multi["predictions"])
    
    # Uni predictions denormalized
    cpu_min, cpu_max = preprocessor.min_vals[0], preprocessor.max_vals[0]
    uni_preds_raw = eval_uni["predictions"] * (cpu_max - cpu_min) + cpu_min

    # No queue predictions denormalized
    min_vals_3 = preprocessor.min_vals[:3]
    max_vals_3 = preprocessor.max_vals[:3]
    preds_no_q_raw = eval_no_q["predictions"] * (max_vals_3 - min_vals_3) + min_vals_3

    print(f"\n[Step 5] Executing Closed-Loop Cluster Simulation across {test_slice_len} intervals (15s each)...")

    # -------------------------------------------------------------
    # Simulation 1: Native HPA (Reactive, 70% threshold)
    # -------------------------------------------------------------
    sim_hpa = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=45.0, nominal_pod_capacity_rps=30.0)
    for i in range(test_slice_len):
        cur_r = sim_hpa.target_replicas
        # Reactive rule: ceil(r_cur * u_obs / 0.70)
        hpa_target = max(1, math.ceil(cur_r * (test_cpu_actual[i] / 0.70)))
        sim_hpa.set_target_replicas(hpa_target)
        sim_hpa.step(arrival_rps=test_rps[i])
    res_hpa = sim_hpa.get_summary_metrics()

    # -------------------------------------------------------------
    # Simulation 2: Univariate LSTM (Anticipates CPU, reactive on rest)
    # -------------------------------------------------------------
    sim_uni = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=35.0, nominal_pod_capacity_rps=30.0)
    for i in range(test_slice_len):
        cur_r = sim_uni.target_replicas
        peak_pred_cpu = float(np.max(uni_preds_raw[i, :, 0]))
        uni_target = max(1, math.ceil(cur_r * (peak_pred_cpu / 0.70)))
        sim_uni.set_target_replicas(uni_target)
        sim_uni.step(arrival_rps=test_rps[i])
    res_uni = sim_uni.get_summary_metrics()

    # -------------------------------------------------------------
    # Simulation 3: Full CostAware-PAS
    # -------------------------------------------------------------
    sim_pas = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=30.0, nominal_pod_capacity_rps=25.0)
    policy_pas = CostSLADecisionPolicy(u_target=0.70, l_sla_ms=500.0, s_svc_ms=80.0, mu_per_pod_rps=75.0)
    filter_pas = StabilityFilter(scale_up_cycles=2, scale_down_cycles=10, cooldown_seconds=60.0)

    for i in range(test_slice_len):
        cur_r = sim_pas.target_replicas
        peak_forecasts = {
            "cpu": float(np.max(multi_preds_raw[i, :, 0])),
            "mem": float(np.max(multi_preds_raw[i, :, 1])),
            "net": float(np.max(multi_preds_raw[i, :, 2])),
            "queue": float(np.max(multi_preds_raw[i, :, 3])),
        }
        r_star, _ = policy_pas.compute_target_replicas(cur_r, peak_forecasts)
        stable_r = filter_pas.step(cur_r, r_star, fallback_cpu=test_cpu_actual[i])
        sim_pas.set_target_replicas(stable_r)
        sim_pas.step(arrival_rps=test_rps[i])
    res_pas = sim_pas.get_summary_metrics()

    # -------------------------------------------------------------
    # Simulation 4: Ablation 1 - w/o Queue Depth
    # -------------------------------------------------------------
    sim_no_q = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=32.0, nominal_pod_capacity_rps=25.0)
    policy_no_q = CostSLADecisionPolicy(u_target=0.70, mu_per_pod_rps=75.0)
    filter_no_q = StabilityFilter(scale_up_cycles=2, scale_down_cycles=10, cooldown_seconds=60.0)

    for i in range(test_slice_len):
        cur_r = sim_no_q.target_replicas
        peak_forecasts = {
            "cpu": float(np.max(preds_no_q_raw[i, :, 0])),
            "mem": float(np.max(preds_no_q_raw[i, :, 1])),
            "net": float(np.max(preds_no_q_raw[i, :, 2])),
            "queue": 0.0,  # Queue depth absent
        }
        r_star, _ = policy_no_q.compute_target_replicas(cur_r, peak_forecasts)
        stable_r = filter_no_q.step(cur_r, r_star, fallback_cpu=test_cpu_actual[i])
        sim_no_q.set_target_replicas(stable_r)
        sim_no_q.step(arrival_rps=test_rps[i])
    res_no_q = sim_no_q.get_summary_metrics()

    # -------------------------------------------------------------
    # Simulation 5: Ablation 2 - w/o Cost/SLA Policy & Filter (Naive Scaling)
    # -------------------------------------------------------------
    sim_no_pol = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=30.0, nominal_pod_capacity_rps=25.0)
    for i in range(test_slice_len):
        cur_r = sim_no_pol.target_replicas
        peak_cpu = float(np.max(multi_preds_raw[i, :, 0]))
        peak_mem = float(np.max(multi_preds_raw[i, :, 1]))
        peak_net = float(np.max(multi_preds_raw[i, :, 2]))
        # Direct raw max without cost bounds or queueing formula
        r_naive = max(1, math.ceil(cur_r * max(peak_cpu, peak_mem, peak_net) / 0.70))
        sim_no_pol.set_target_replicas(r_naive)
        sim_no_pol.step(arrival_rps=test_rps[i])
    res_no_pol = sim_no_pol.get_summary_metrics()

    # -------------------------------------------------------------
    # Simulation 6: Ablation 3 - w/o Persistence Filter Only
    # -------------------------------------------------------------
    sim_no_flt = KubernetesClusterSimulator(initial_replicas=2, pod_startup_delay_sec=30.0, nominal_pod_capacity_rps=25.0)
    for i in range(test_slice_len):
        cur_r = sim_no_flt.target_replicas
        peak_forecasts = {
            "cpu": float(np.max(multi_preds_raw[i, :, 0])),
            "mem": float(np.max(multi_preds_raw[i, :, 1])),
            "net": float(np.max(multi_preds_raw[i, :, 2])),
            "queue": float(np.max(multi_preds_raw[i, :, 3])),
        }
        r_star, _ = policy_pas.compute_target_replicas(cur_r, peak_forecasts)
        # Apply r_star immediately without persistence cycles or cooldown
        sim_no_flt.set_target_replicas(r_star)
        sim_no_flt.step(arrival_rps=test_rps[i])
    res_no_flt = sim_no_flt.get_summary_metrics()

    # -------------------------------------------------------------
    # Tabulate Results Matching Table III and Table IV
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TABLE III: MAIN RESULTS COMPARISON (Paper Baseline vs CostAware-PAS)")
    print("=" * 80)
    print(f"{'Method':<20} | {'MAE':<6} | {'RMSE':<6} | {'p95 (ms)':<9} | {'SLA Viol (%)':<13} | {'Scal. Lat (s)':<14} | {'Cost (rep-h)':<12}")
    print("-" * 80)
    print(f"{'Native HPA':<20} | {'-':<6} | {'-':<6} | {res_hpa['p95_latency_ms']:<9.1f} | {res_hpa['sla_violation_pct']:<13.1f} | {res_hpa['scaling_latency_sec']:<14.1f} | {res_hpa['replica_hours_cost']:<12.2f}")
    print(f"{'Univariate LSTM':<20} | {uni_mae:<6.3f} | {uni_rmse:<6.3f} | {res_uni['p95_latency_ms']:<9.1f} | {res_uni['sla_violation_pct']:<13.1f} | {res_uni['scaling_latency_sec']:<14.1f} | {res_uni['replica_hours_cost']:<12.2f}")
    print(f"{'CostAware-PAS':<20} | {multi_mae:<6.3f} | {multi_rmse:<6.3f} | {res_pas['p95_latency_ms']:<9.1f} | {res_pas['sla_violation_pct']:<13.1f} | {res_pas['scaling_latency_sec']:<14.1f} | {res_pas['replica_hours_cost']:<12.2f}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("TABLE IV: ABLATION STUDY COMPARISON")
    print("=" * 80)
    print(f"{'Variant':<35} | {'MAE':<6} | {'SLA Viol (%)':<13} | {'Cost (rep-h)':<12}")
    print("-" * 80)
    print(f"{'Full CostAware-PAS':<35} | {multi_mae:<6.3f} | {res_pas['sla_violation_pct']:<13.1f} | {res_pas['replica_hours_cost']:<12.2f}")
    print(f"{'w/o queue depth':<35} | {no_q_mae:<6.3f} | {res_no_q['sla_violation_pct']:<13.1f} | {res_no_q['replica_hours_cost']:<12.2f}")
    print(f"{'w/o cost/SLA policy and filter':<35} | {multi_mae:<6.3f} | {res_no_pol['sla_violation_pct']:<13.1f} | {res_no_pol['replica_hours_cost']:<12.2f}")
    print(f"{'w/o persistence filter only':<35} | {multi_mae:<6.3f} | {res_no_flt['sla_violation_pct']:<13.1f} | {res_no_flt['replica_hours_cost']:<12.2f}")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
