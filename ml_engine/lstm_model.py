import numpy as np
from typing import Any, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TorchLSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # take last output
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)


class TorchLSTMRegressor:
    def __init__(self, input_size: int, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = TorchLSTMNet(input_size=input_size).to(self.device)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 10, batch_size: int = 32, lr: float = 1e-3):
        import numpy as np
        # Coerce to numpy arrays
        X_np = np.asarray(X_train, dtype=np.float32)
        y_np = np.asarray(y_train, dtype=np.float32).reshape(-1)
        X_tensor = torch.tensor(X_np, dtype=torch.float32)
        y_tensor = torch.tensor(y_np, dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                preds = self.model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            xb = torch.tensor(X, dtype=torch.float32).to(self.device)
            preds = self.model(xb).cpu().numpy()
        return preds


def train_lstm(X_train: Any, y_train: Any, **kwargs) -> TorchLSTMRegressor:
    """Train a PyTorch LSTM regressor and return a wrapper with a sklearn-like interface.

    This function will coerce pandas inputs (DataFrame/Series) into numpy arrays and ensure
    shapes are correct for the PyTorch model.
    """
    import numpy as np

    # Ensure X_train is a numpy array of shape (n_samples, seq_len, input_size)
    X_np = np.asarray(X_train, dtype=np.float32)
    if X_np.ndim == 2:
        # if shape is (n_samples, features) assume features are (seq_len * input_size) and reshape is required
        raise ValueError("X_train must be 3D: (n_samples, seq_len, input_size) for the LSTM model")
    if X_np.ndim != 3:
        raise ValueError(f"X_train must be a 3D array; got shape {X_np.shape}")

    # Ensure y_train is a 1D numpy array
    y_np = np.asarray(y_train, dtype=np.float32).reshape(-1)

    input_size = int(X_np.shape[2])
    model = TorchLSTMRegressor(input_size=input_size, device='cpu')
    model.fit(X_np, y_np, **kwargs)
    return model