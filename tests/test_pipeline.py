"""
End-to-end verification tests for CostAware-PAS components.
"""

import tempfile
from pathlib import Path
import numpy as np
import torch

from data.generator import generate_bursty_telemetry
from data.preprocessor import TelemetryPreprocessor
from models.lstm_from_scratch import MultivariateCostAwareLSTMScratch, LSTMCellScratch
from models.lstm_pytorch import MultivariateCostAwareLSTM, UnivariateLSTM
from decision_engine.cost_sla_policy import CostSLADecisionPolicy
from decision_engine.stability_filter import StabilityFilter
from controller.k8s_controller import CostAwareK8sController


def test_scratch_lstm():
    cell = LSTMCellScratch(input_dim=4, hidden_dim=16, seed=42)
    x_t = np.random.randn(4, 5)
    h_prev = np.zeros((16, 5))
    c_prev = np.zeros((16, 5))
    h_t, c_t, _ = cell.step(x_t, h_prev, c_prev)
    assert h_t.shape == (16, 5)
    assert c_t.shape == (16, 5)

    net = MultivariateCostAwareLSTMScratch(input_dim=4, seq_len=20, horizon=4, hidden1=64, hidden2=32)
    X = np.random.uniform(0, 1, (4, 20, 4))
    out = net.predict(X)
    assert out.shape == (4, 4, 4)


def test_pytorch_models():
    multi = MultivariateCostAwareLSTM(input_dim=4, seq_len=20, horizon=4)
    uni = UnivariateLSTM(seq_len=20, horizon=4)
    x_m = torch.randn(3, 20, 4)
    x_u = torch.randn(3, 20, 1)
    assert multi(x_m).shape == (3, 4, 4)
    assert uni(x_u).shape == (3, 4, 1)


def test_preprocessor_csv_and_scaler_roundtrip(tmp_path: Path):
    raw = generate_bursty_telemetry(total_steps=300, seed=7)
    csv_file = tmp_path / "telemetry.csv"

    import pandas as pd
    df = pd.DataFrame({
        "cpu": raw["cpu"],
        "mem": raw["mem"],
        "net": raw["net"],
        "queue": raw["queue"],
    })
    df.to_csv(csv_file, index=False)

    loaded = TelemetryPreprocessor.load_from_csv(str(csv_file))
    prep = TelemetryPreprocessor(window_size=20, horizon=4)
    ds = prep.prepare_dataset(loaded)
    assert ds["X_train"].shape[1:] == (20, 4)
    assert ds["y_train"].shape[1:] == (4, 4)

    scaler_path = tmp_path / "scaler.json"
    prep.save_scaler(str(scaler_path))
    prep2 = TelemetryPreprocessor.load_scaler(str(scaler_path))

    sample = np.array([[0.5, 0.4, 0.3, 12.0]])
    roundtrip = prep2.inverse_transform(prep2.transform(sample))
    assert np.allclose(sample, roundtrip, atol=1e-6)


def test_decision_policy_and_stability_filter():
    policy = CostSLADecisionPolicy(u_target=0.70, l_sla_ms=500.0, s_svc_ms=80.0, mu_per_pod_rps=30.0)
    r_star, info = policy.compute_target_replicas(
        current_replicas=2,
        peak_forecasts={"cpu": 0.85, "mem": 0.40, "net": 0.30, "queue": 40.0},
    )
    assert info["r_cpu"] == 3
    assert info["r_sla"] == 4
    assert r_star == 4

    flt = StabilityFilter(scale_up_cycles=2, scale_down_cycles=10, cooldown_seconds=60.0)
    # 1st cycle > current: hold
    assert flt.step(2, 4) == 2
    # 2nd consecutive cycle > current: scale up (max +3)
    assert flt.step(2, 4) == 4
    # In cooldown: hold even if r_star changes
    assert flt.step(4, 6) == 4


def test_live_controller_dry_run(tmp_path: Path):
    prep = TelemetryPreprocessor(window_size=20, horizon=4)
    prep.fit_normalizer(np.array([[0.1, 0.2, 0.05, 0.0], [0.9, 0.8, 0.9, 50.0]]))
    scaler_path = tmp_path / "scaler.json"
    prep.save_scaler(str(scaler_path))

    multi = MultivariateCostAwareLSTM()
    multi_path = tmp_path / "multi.pt"
    torch.save(multi.state_dict(), multi_path)

    uni = UnivariateLSTM()
    uni_path = tmp_path / "uni.pt"
    torch.save(uni.state_dict(), uni_path)

    log_csv = tmp_path / "run.csv"
    ctrl = CostAwareK8sController(
        model_weights_path=str(multi_path),
        univariate_weights_path=str(uni_path),
        scaler_path=str(scaler_path),
        mode="costaware",
        dry_run=True,
        log_csv=str(log_csv),
    )
    # Warm up 20 steps + 3 active inference steps
    for _ in range(23):
        ctrl.run_step(interval_seconds=15.0)
    ctrl.save_and_print_summary(interval_seconds=15.0)
    assert log_csv.exists()
    assert len(ctrl.records) == 23

