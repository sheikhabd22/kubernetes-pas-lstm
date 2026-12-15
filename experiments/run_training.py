"""
Model Training and Forecasting Benchmark Script for CostAware-PAS.

Supports training on:
  - Real Prometheus telemetry CSV collected on Ubuntu/Kubernetes (--csv data/real_cluster_telemetry.csv)
  - Synthetic bursty workload telemetry (default fallback when --csv is omitted)

Trains and evaluates:
  1. Univariate LSTM (CPU-only baseline)
  2. CostAware-PAS Multivariate LSTM (CPU, Mem, Net, Queue Depth)

Saves:
  - models/multivariate_lstm_weights.pt
  - models/univariate_lstm_weights.pt
  - models/scaler_params.json
"""

import argparse
from pathlib import Path
import torch

from data.generator import generate_bursty_telemetry
from data.preprocessor import TelemetryPreprocessor
from models.lstm_pytorch import MultivariateCostAwareLSTM, UnivariateLSTM
from models.trainer import train_model, evaluate_model


def run_training_experiment(
    csv_path: str = None,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 64,
    lr: float = 0.001,
    output_dir: str = "models",
):
    print("=" * 70)
    print("CostAware-PAS: Workload Forecasting Model Training & Evaluation")
    print("=" * 70)

    # 1. Load real Prometheus CSV or fallback to synthetic telemetry
    if csv_path:
        print(f"[1/4] Loading real cluster Prometheus telemetry from {csv_path}...")
        raw_telemetry = TelemetryPreprocessor.load_from_csv(csv_path)
        print(f"      Loaded {len(raw_telemetry['cpu'])} intervals.")
    else:
        print("[1/4] Generating synthetic Locust bursty workload telemetry (4,000 steps, dt=15s)...")
        raw_telemetry = generate_bursty_telemetry(total_steps=4000, seed=42)

    # 2. Preprocess & Windowing with 70% train / 15% val / 15% test split
    print("[2/4] Preprocessing, zero-leakage min-max scaling, sliding windows (W=20, H=4)...")
    preprocessor = TelemetryPreprocessor(window_size=20, horizon=4)
    data = preprocessor.prepare_dataset(raw_telemetry)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print("      Dataset shapes:")
    print(f"      Train: X={X_train.shape}, y={y_train.shape}")
    print(f"      Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"      Test:  X={X_test.shape}, y={y_test.shape}")

    # 3. Train Baseline CPU-only Model
    print("\n[3/4] Training Baseline Univariate LSTM (CPU-only)...")
    X_train_cpu = X_train[:, :, :1]
    y_train_cpu = y_train[:, :, :1]
    X_val_cpu = X_val[:, :, :1]
    y_val_cpu = y_val[:, :, :1]
    X_test_cpu = X_test[:, :, :1]
    y_test_cpu = y_test[:, :, :1]

    cpu_model = UnivariateLSTM(seq_len=20, horizon=4)
    train_model(
        cpu_model,
        X_train_cpu,
        y_train_cpu,
        X_val_cpu,
        y_val_cpu,
        lr=lr,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        verbose=False,
    )
    res_cpu = evaluate_model(cpu_model, X_test_cpu, y_test_cpu)
    print(f"      Univariate (CPU) Test -> MAE: {res_cpu['metrics']['mae']:.4f}, RMSE: {res_cpu['metrics']['rmse']:.4f}")

    # 4. Train Full Multivariate CostAware-PAS Model
    print("\n[4/4] Training Multivariate LSTM (CPU, Memory, Network I/O, Queue Depth)...")
    multi_model = MultivariateCostAwareLSTM(
        input_dim=4,
        seq_len=20,
        horizon=4,
        hidden1=64,
        hidden2=32,
        dropout_rate=0.2,
    )
    train_model(
        multi_model,
        X_train,
        y_train,
        X_val,
        y_val,
        lr=lr,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        verbose=False,
    )
    res_multi = evaluate_model(multi_model, X_test, y_test)
    print(f"      Multivariate Test     -> MAE: {res_multi['metrics']['mae']:.4f}, RMSE: {res_multi['metrics']['rmse']:.4f}")

    # Comparison summary
    mae_diff = ((res_cpu["metrics"]["mae"] - res_multi["metrics"]["mae"]) / max(1e-8, res_cpu["metrics"]["mae"])) * 100
    rmse_diff = ((res_cpu["metrics"]["rmse"] - res_multi["metrics"]["rmse"]) / max(1e-8, res_cpu["metrics"]["rmse"])) * 100

    print("\n" + "=" * 70)
    print("Forecasting Accuracy Summary (Normalized Load Scale):")
    print(f"  Univariate LSTM:   MAE = {res_cpu['metrics']['mae']:.4f} | RMSE = {res_cpu['metrics']['rmse']:.4f}")
    print(f"  CostAware-PAS:     MAE = {res_multi['metrics']['mae']:.4f} | RMSE = {res_multi['metrics']['rmse']:.4f}")
    print(f"  Accuracy Gain:     {mae_diff:.1f}% lower MAE | {rmse_diff:.1f}% lower RMSE")
    print("=" * 70)

    # Save weights and scaler parameters for live K8s controller
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    multi_weights_path = out_path / "multivariate_lstm_weights.pt"
    uni_weights_path = out_path / "univariate_lstm_weights.pt"
    scaler_path = out_path / "scaler_params.json"

    torch.save(multi_model.state_dict(), multi_weights_path)
    torch.save(cpu_model.state_dict(), uni_weights_path)
    preprocessor.save_scaler(str(scaler_path))

    print(f"Saved multivariate weights -> {multi_weights_path}")
    print(f"Saved univariate weights   -> {uni_weights_path}")
    print(f"Saved scaler parameters    -> {scaler_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CostAware-PAS LSTM forecasters")
    parser.add_argument("--csv", default=None, help="Path to real Prometheus telemetry CSV")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--output-dir", default="models", help="Directory to save model weights and scaler")
    args = parser.parse_args()

    run_training_experiment(
        csv_path=args.csv,
        max_epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
    )
