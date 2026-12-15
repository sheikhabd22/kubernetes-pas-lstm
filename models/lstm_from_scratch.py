"""
Pure NumPy implementation of the Multivariate LSTM architecture from scratch,
strictly conforming to Equations (1)-(6) of the research paper:
'Multivariate LSTM-Based Predictive Auto-Scaling for Kubernetes (CostAware-PAS)'.

Paper Model Architecture:
- Input: x_t = [c_t, m_t, n_t, q_t]^T (CPU, Mem, Net I/O, Queue Depth)
- Sliding input sequence: W = 20 time steps (5 minutes)
- LSTM Layer 1: 64 hidden units
- Dropout: rate = 0.2
- LSTM Layer 2: 32 hidden units
- Dense Output Layer: Maps final hidden state to H x 4 forecast (H = 4 time steps)
"""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid activation function: sigma(z) = 1 / (1 + exp(-z))."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def sigmoid_derivative(sig_x: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid given sigmoid output."""
    return sig_x * (1.0 - sig_x)


def tanh_derivative(tanh_x: np.ndarray) -> np.ndarray:
    """Derivative of tanh given tanh output."""
    return 1.0 - np.square(tanh_x)


class LSTMCellScratch:
    """
    Standard LSTM Cell implemented from scratch following Equations (1)-(6):
      (1) f_t = sigma(W_f x_t + U_f h_{t-1} + b_f)
      (2) i_t = sigma(W_i x_t + U_i h_{t-1} + b_i)
      (3) c_tilde_t = tanh(W_c x_t + U_c h_{t-1} + b_c)
      (4) c_t = f_t * c_{t-1} + i_t * c_tilde_t
      (5) o_t = sigma(W_o x_t + U_o h_{t-1} + b_o)
      (6) h_t = o_t * tanh(c_t)
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)

        # Xavier/Glorot uniform initialization
        scale_x = np.sqrt(6.0 / (input_dim + hidden_dim))
        scale_h = np.sqrt(6.0 / (hidden_dim + hidden_dim))

        # Weight matrices for input x_t: shape (hidden_dim, input_dim)
        self.W_f = rng.uniform(-scale_x, scale_x, (hidden_dim, input_dim))
        self.W_i = rng.uniform(-scale_x, scale_x, (hidden_dim, input_dim))
        self.W_c = rng.uniform(-scale_x, scale_x, (hidden_dim, input_dim))
        self.W_o = rng.uniform(-scale_x, scale_x, (hidden_dim, input_dim))

        # Recurrent weights for hidden state h_{t-1}: shape (hidden_dim, hidden_dim)
        self.U_f = rng.uniform(-scale_h, scale_h, (hidden_dim, hidden_dim))
        self.U_i = rng.uniform(-scale_h, scale_h, (hidden_dim, hidden_dim))
        self.U_c = rng.uniform(-scale_h, scale_h, (hidden_dim, hidden_dim))
        self.U_o = rng.uniform(-scale_h, scale_h, (hidden_dim, hidden_dim))

        # Biases: initialize forget gate bias to 1.0 (standard best practice) and others to 0.0
        self.b_f = np.ones((hidden_dim, 1))
        self.b_i = np.zeros((hidden_dim, 1))
        self.b_c = np.zeros((hidden_dim, 1))
        self.b_o = np.zeros((hidden_dim, 1))

    def step(self, x_t: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray):
        """
        Single recurrent step.
        Parameters:
            x_t: (input_dim, batch_size)
            h_prev: (hidden_dim, batch_size)
            c_prev: (hidden_dim, batch_size)
        Returns:
            h_t, c_t, cache (saved values for backpropagation)
        """
        # Eq (1): Forget Gate
        f_t = sigmoid(self.W_f @ x_t + self.U_f @ h_prev + self.b_f)

        # Eq (2): Input Gate
        i_t = sigmoid(self.W_i @ x_t + self.U_i @ h_prev + self.b_i)

        # Eq (3): Candidate Cell State
        c_tilde_t = np.tanh(self.W_c @ x_t + self.U_c @ h_prev + self.b_c)

        # Eq (4): New Cell State
        c_t = f_t * c_prev + i_t * c_tilde_t

        # Eq (5): Output Gate
        o_t = sigmoid(self.W_o @ x_t + self.U_o @ h_prev + self.b_o)

        # Eq (6): New Hidden State
        tanh_c_t = np.tanh(c_t)
        h_t = o_t * tanh_c_t

        cache = (x_t, h_prev, c_prev, f_t, i_t, c_tilde_t, c_t, tanh_c_t, o_t)
        return h_t, c_t, cache


class LSTMLayerScratch:
    """Sequence processing over time horizon W using LSTMCellScratch."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42):
        self.cell = LSTMCellScratch(input_dim, hidden_dim, seed=seed)
        self.hidden_dim = hidden_dim

    def forward(self, X: np.ndarray, initial_states=None):
        """
        Forward pass over sequence.
        Parameters:
            X: Input tensor of shape (batch_size, seq_len, input_dim)
        Returns:
            H_seq: Output tensor of shape (batch_size, seq_len, hidden_dim)
            (h_final, c_final): States at final time step t = W
        """
        batch_size, seq_len, _ = X.shape

        if initial_states is None:
            h_t = np.zeros((self.hidden_dim, batch_size))
            c_t = np.zeros((self.hidden_dim, batch_size))
        else:
            h_t, c_t = initial_states

        h_list = []
        caches = []

        for t in range(seq_len):
            # Shape for step: (input_dim, batch_size)
            x_t = X[:, t, :].T
            h_t, c_t, cache = self.cell.step(x_t, h_t, c_t)
            h_list.append(h_t.T)  # Shape (batch_size, hidden_dim)
            caches.append(cache)

        # Stack into (batch_size, seq_len, hidden_dim)
        H_seq = np.stack(h_list, axis=1)
        return H_seq, (h_t, c_t), caches


class DropoutScratch:
    """Dropout regularization layer with inverted scaling."""

    def __init__(self, drop_rate: float = 0.2, seed: int = 42):
        self.drop_rate = drop_rate
        self.rng = np.random.default_rng(seed)
        self.mask = None

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.drop_rate <= 0.0:
            return X
        retain_rate = 1.0 - self.drop_rate
        self.mask = (self.rng.random(X.shape) < retain_rate) / retain_rate
        return X * self.mask


class DenseLayerScratch:
    """Fully connected output layer mapping hidden state to forecast."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42):
        self.in_features = in_features
        self.out_features = out_features
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.uniform(-scale, scale, (out_features, in_features))
        self.b = np.zeros((out_features, 1))

    def forward(self, h: np.ndarray) -> np.ndarray:
        """
        Parameters:
            h: shape (batch_size, in_features)
        Returns:
            out: shape (batch_size, out_features)
        """
        # h.T shape (in_features, batch_size)
        out = (self.W @ h.T + self.b).T
        return out


class MultivariateCostAwareLSTMScratch:
    """
    Complete CostAware-PAS Multivariate Forecasting Network from Scratch.

    Architecture (Section III.D):
      1. Input: (batch_size, W=20, 4)
      2. LSTM Layer 1: 64 hidden units
      3. Dropout: 0.2
      4. LSTM Layer 2: 32 hidden units
      5. Dense Layer: 32 -> (H * 4) = 16 outputs
      6. Reshape to (batch_size, H=4, 4)
    """

    def __init__(
        self,
        input_dim: int = 4,
        seq_len: int = 20,
        horizon: int = 4,
        hidden1: int = 64,
        hidden2: int = 32,
        dropout_rate: float = 0.2,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.horizon = horizon
        self.output_dim = horizon * input_dim  # 4 * 4 = 16

        self.lstm1 = LSTMLayerScratch(input_dim, hidden1, seed=seed)
        self.dropout = DropoutScratch(dropout_rate, seed=seed + 1)
        self.lstm2 = LSTMLayerScratch(hidden1, hidden2, seed=seed + 2)
        self.dense = DenseLayerScratch(hidden2, self.output_dim, seed=seed + 3)

    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Forward inference through the complete multivariate pipeline.
        Parameters:
            X: Input sequences of shape (batch_size, 20, 4)
            training: Whether to enable dropout
        Returns:
            Forecast of shape (batch_size, 4, 4) where the 4 future steps contain:
            [CPU, Memory, Network I/O, Queue Depth]
        """
        batch_size = X.shape[0]

        # 1. First LSTM layer: (batch_size, 20, 4) -> (batch_size, 20, 64)
        h_seq1, _, _ = self.lstm1.forward(X)

        # 2. Dropout layer (0.2)
        h_seq1_drop = self.dropout.forward(h_seq1, training=training)

        # 3. Second LSTM layer: (batch_size, 20, 64) -> (batch_size, 20, 32)
        _, (h2_final, _), _ = self.lstm2.forward(h_seq1_drop)
        # h2_final is (32, batch_size) -> transpose to (batch_size, 32)
        h2_last = h2_final.T

        # 4. Dense projection: (batch_size, 32) -> (batch_size, 16)
        out_flat = self.dense.forward(h2_last)

        # 5. Reshape to forecast horizon: (batch_size, H=4, features=4)
        forecast = out_flat.reshape(batch_size, self.horizon, self.input_dim)
        return forecast

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Evaluation mode inference."""
        return self.forward(X, training=False)

