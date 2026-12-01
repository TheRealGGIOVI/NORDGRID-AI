"""PyTorch Deep Learning Temporal 1D-CNN + Residual Gated Network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..features import FEATURE_COLUMNS


class _TemporalResNet(nn.Module):
    """Compact 1D-Conv feature stem + Residual Gated MLP blocks for grid forecasting."""

    def __init__(self, in_features: int, hidden_dim: int = 96, dropout: float = 0.08) -> None:
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        stem_dim = in_features * 16 + in_features
        self.proj = nn.Sequential(
            nn.Linear(stem_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv_feat = self.conv_stem(x.unsqueeze(1))
        h = self.proj(torch.cat([x, conv_feat], dim=1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h).squeeze(-1)


class PyTorchTemporalForecaster:
    """Deterministic PyTorch neural forecaster trained on standardized causal features."""

    name = "PyTorch TemporalNet"

    def __init__(
        self,
        epochs: int = 22,
        batch_size: int = 256,
        lr: float = 2.5e-3,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.feature_names = list(FEATURE_COLUMNS)
        self.scaler = StandardScaler()
        self.y_mean = 0.0
        self.y_std = 1.0
        self.device = torch.device("cpu")
        self.net: _TemporalResNet | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PyTorchTemporalForecaster":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_mat = X[self.feature_names].to_numpy(dtype=np.float32)
        X_scaled = self.scaler.fit_transform(X_mat).astype(np.float32)

        y_arr = np.asarray(y, dtype=np.float32)
        self.y_mean = float(y_arr.mean())
        self.y_std = float(y_arr.std()) or 1.0
        y_norm = (y_arr - self.y_mean) / self.y_std

        dataset = TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_norm))
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=generator)

        self.net = _TemporalResNet(in_features=len(self.feature_names)).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        criterion = nn.HuberLoss(delta=1.5)

        self.net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                pred = self.net(bx.to(self.device))
                loss = criterion(pred, by.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("PyTorchTemporalForecaster must be fit before calling predict.")
        X_mat = X[self.feature_names].to_numpy(dtype=np.float32)
        X_scaled = self.scaler.transform(X_mat).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            preds_norm = self.net(torch.from_numpy(X_scaled).to(self.device)).cpu().numpy()
        return preds_norm.astype(float) * self.y_std + self.y_mean
