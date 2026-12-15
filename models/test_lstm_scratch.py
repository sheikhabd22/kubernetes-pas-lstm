"""
Verification script for MultivariateCostAwareLSTMScratch.
Tests forward pass shapes, state consistency, and numerical stability.
"""

import sys
import numpy as np
from models.lstm_from_scratch import MultivariateCostAwareLSTMScratch, LSTMCellScratch


def test_lstm_cell():
    input_dim = 4
    hidden_dim = 64
    batch_size = 8

    cell = LSTMCellScratch(input_dim, hidden_dim, seed=42)
    x_t = np.random.randn(input_dim, batch_size)
    h_prev = np.zeros((hidden_dim, batch_size))
    c_prev = np.zeros((hidden_dim, batch_size))

    h_t, c_t, cache = cell.step(x_t, h_prev, c_prev)

    assert h_t.shape == (hidden_dim, batch_size), f"Expected {(hidden_dim, batch_size)}, got {h_t.shape}"
    assert c_t.shape == (hidden_dim, batch_size), f"Expected {(hidden_dim, batch_size)}, got {c_t.shape}"
    # Verify bounds: tanh output must be within [-1, 1], sigmoid gates within [0, 1]
    assert np.all(h_t >= -1.0) and np.all(h_t <= 1.0), "h_t output outside [-1, 1]"
    f_t, i_t, _, _, o_t = cache[3], cache[4], cache[5], cache[6], cache[8]
    assert np.all(f_t >= 0.0) and np.all(f_t <= 1.0), "Forget gate output outside [0, 1]"
    assert np.all(i_t >= 0.0) and np.all(i_t <= 1.0), "Input gate output outside [0, 1]"
    assert np.all(o_t >= 0.0) and np.all(o_t <= 1.0), "Output gate output outside [0, 1]"
    print("✓ LSTMCellScratch passed unit checks.")


def test_multivariate_lstm_network():
    # Specifications from CostAware-PAS paper:
    # W = 20 steps (5 min history), H = 4 steps (1 min forecast), 4 features [CPU, Mem, Net, Queue]
    # Layer 1 = 64 units, Dropout = 0.2, Layer 2 = 32 units, Dense = 16 outputs
    batch_size = 16
    W = 20
    H = 4
    num_features = 4

    model = MultivariateCostAwareLSTMScratch(
        input_dim=num_features,
        seq_len=W,
        horizon=H,
        hidden1=64,
        hidden2=32,
        dropout_rate=0.2,
        seed=123,
    )

    # Random batch of normalized metric sequences in range [0, 1]
    X_sample = np.random.uniform(0.0, 1.0, (batch_size, W, num_features))
    forecast = model.predict(X_sample)

    assert forecast.shape == (batch_size, H, num_features), (
        f"Expected output shape {(batch_size, H, num_features)}, got {forecast.shape}"
    )
    assert not np.isnan(forecast).any(), "Forecast contains NaN!"
    assert not np.isinf(forecast).any(), "Forecast contains Inf!"

    print(f"✓ MultivariateCostAwareLSTMScratch passed forward pass.")
    print(f"  Input Shape:    {X_sample.shape} -> (batch_size={batch_size}, W={W}, features={num_features})")
    print(f"  Forecast Shape: {forecast.shape} -> (batch_size={batch_size}, H={H}, features={num_features})")
    print(f"  Sample Prediction (batch 0, step 0): {forecast[0, 0, :]}")


if __name__ == "__main__":
    test_lstm_cell()
    test_multivariate_lstm_network()
    print("\nAll Scratch LSTM tests successfully passed!")

