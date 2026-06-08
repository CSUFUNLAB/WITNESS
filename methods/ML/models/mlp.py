import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class AdaptiveNorm1d(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(num_features)
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, x):
        if self.training and x.shape[0] > 1:
            return self.batch_norm(x)
        return self.layer_norm(x)


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=32, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            AdaptiveNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class MLPModel:
    def __init__(
        self,
        epochs=80,
        lr=1e-3,
        batch_size=32,
        threshold=0.5,
        hidden_dim=32,
        dropout=0.4,
    ):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.threshold = threshold
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.model = None
        self.task_type = None

    def fit(self, X, y):
        X = torch.tensor(X, dtype=torch.float32)
        input_dim = X.shape[1]

        if np.ndim(y) == 2 and y.shape[1] > 1:
            self.task_type = "multilabel"
            y_tensor = torch.tensor(y, dtype=torch.float32)
            output_dim = y_tensor.shape[1]

            num_pos = torch.sum(y_tensor, dim=0)
            num_neg = y_tensor.shape[0] - num_pos
            pos_weight = torch.clamp(
                torch.sqrt(num_neg / (num_pos + 1e-6)),
                min=1.0,
                max=10.0
            )
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            classes = np.unique(y)
            if len(classes) == 2:
                self.task_type = "binary"
                y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
                output_dim = 1

                num_pos = torch.sum(y_tensor)
                num_neg = y_tensor.shape[0] - num_pos
                pos_weight = torch.clamp(
                    torch.sqrt(num_neg / (num_pos + 1e-6)),
                    min=1.0,
                    max=10.0
                )
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.view(1))
            else:
                self.task_type = "multiclass"
                y_tensor = torch.tensor(y, dtype=torch.long)
                output_dim = len(classes)
                criterion = nn.CrossEntropyLoss()

        self.model = SimpleMLP(
            input_dim,
            output_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        dataset = TensorDataset(X, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X = torch.tensor(X, dtype=torch.float32)
            logits = self.model(X)

            if self.task_type == "multilabel":
                probs = torch.sigmoid(logits).numpy()
                return (probs >= self.threshold).astype(int)

            if self.task_type == "binary":
                probs = torch.sigmoid(logits).numpy().reshape(-1)
                return (probs >= self.threshold).astype(int)

            return torch.argmax(logits, dim=1).numpy()
