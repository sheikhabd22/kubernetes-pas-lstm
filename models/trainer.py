"""
Model Training and Evaluation Pipeline for CostAware-PAS.

Implements Section III.D & Section IV.B:
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam (lr = 0.001)
- Batch Size: 64
- Maximum Epochs: 100
- Early Stopping: Patience = 10 epochs on validation loss
- Evaluation: MAE and RMSE on the normalized load scale (Eq. 11)
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes MAE and RMSE according to Equation (11):
      MAE = (1/N) * sum(|y_i - y_hat_i|)
      RMSE = sqrt((1/N) * sum((y_i - y_hat_i)^2))
    """
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean(np.square(y_true - y_pred))))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4)}


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float = 0.001,
    batch_size: int = 64,
    max_epochs: int = 100,
    patience: int = 10,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    """
    Trains PyTorch model with early stopping.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Convert to DataLoaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs + 1):
        # Training loop
        model.train()
        train_loss_accum = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_accum += loss.item() * batch_x.size(0)

        epoch_train_loss = train_loss_accum / len(train_dataset)
        history["train_loss"].append(epoch_train_loss)

        # Validation loop
        model.eval()
        val_loss_accum = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                val_loss_accum += loss.item() * batch_x.size(0)

        epoch_val_loss = val_loss_accum / len(val_dataset)
        history["val_loss"].append(epoch_val_loss)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"Epoch {epoch:3d}/{max_epochs:3d} - Train Loss: {epoch_train_loss:.6f} - Val Loss: {epoch_val_loss:.6f}")

        # Early stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.6f}")
                break

    # Restore best model weights
    if best_weights is not None:
        model.load_state_dict(best_weights)

    return {
        "model": model,
        "best_val_loss": best_val_loss,
        "history": history,
        "stopped_epoch": epoch,
    }


def evaluate_model(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str = "cpu",
) -> dict:
    """
    Evaluates model on test partition and outputs MAE and RMSE.
    """
    model.eval()
    with torch.no_grad():
        test_x_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds = model(test_x_tensor).cpu().numpy()

    metrics = compute_metrics(y_test, preds)
    return {"metrics": metrics, "predictions": preds}

