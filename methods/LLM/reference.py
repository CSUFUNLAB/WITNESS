"""The learned 72-to-10 reference network used for reasoning consistency."""

import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from witness_data import MODALITIES
from .data import STATES, read_archive
from .state_rules import FEATURE_NAMES, build_node_semantic_feature_maps


class StateMLP(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(inputs, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, STATES),
        )

    def forward(self, x):
        return self.layers(x)


def feature_layout(fields):
    return [f"{modality}:{name}" for modality in MODALITIES for name in fields[modality]]


def observed_nodes(part, rows):
    mask = part["mask"][rows]
    observations = [part["observations"][name][rows][mask] for name in MODALITIES]
    return np.concatenate(observations, axis=1)


def rule_targets(part, warning_fields):
    results = []
    for fault_type, node, warning, mask in zip(
        part["types"], part["nodes"], part["observations"]["warning"], part["mask"],
    ):
        warning = np.nan_to_num(warning, nan=0.0, posinf=0.0, neginf=0.0)
        slots = np.flatnonzero(mask).tolist()
        row = {
            "actual_fault_type": str(fault_type),
            "actual_fault_node": int(node),
            "per_node_features": {slot: dict(zip(warning_fields, warning[slot])) for slot in slots},
        }
        _, maps = build_node_semantic_feature_maps(row, slots)
        results.extend([maps[slot][name] for name in FEATURE_NAMES] for slot in slots)
    return np.asarray(results, dtype=np.float32)


def transform(values, fill, mean, scale):
    values = np.asarray(values, dtype=np.float64)
    values = np.where(np.isfinite(values), values, fill)
    return ((values - mean) / scale).astype(np.float32)


def train_reference(training, fields, destination, epochs=150, seed=42):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # The split loader orders rows by sample ID and then by anonymous slot.
    raw = observed_nodes(training, slice(None))
    finite = np.where(np.isfinite(raw), raw, np.nan)
    fill = np.asarray([np.nanmedian(col) if np.isfinite(col).any() else 0.0 for col in finite.T])
    scaler = StandardScaler().fit(np.where(np.isfinite(raw), raw, fill))
    x = torch.from_numpy(transform(raw, fill, scaler.mean_, scaler.scale_))
    y = torch.from_numpy(rule_targets(training, fields["warning"]))
    model = StateMLP(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(x), generator=rng).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[rows]), y[rows])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite reference training loss.")
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Reference epoch {epoch}/{epochs}", flush=True)
    weights = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    with destination.open("xb") as stream:
        np.savez_compressed(
            stream, **weights, fill=fill, mean=scaler.mean_, scale=scaler.scale_,
            feature_layout=np.asarray(feature_layout(fields)), state_names=np.asarray(FEATURE_NAMES),
        )


def predict_reference(data, fields, weights_path):
    weights = read_archive(weights_path)
    if (weights["feature_layout"].tolist() != feature_layout(fields)
            or weights["state_names"].tolist() != FEATURE_NAMES):
        raise ValueError("The reference weights and dataset feature layouts differ.")
    model = StateMLP(len(weights["feature_layout"])).eval()
    model.load_state_dict({name: torch.from_numpy(weights[name]) for name in model.state_dict()})
    predictions = {}
    for split, part in data.items():
        mask = part["mask"]
        raw = observed_nodes(part, slice(None))
        x = torch.from_numpy(transform(raw, weights["fill"], weights["mean"], weights["scale"]))
        with torch.inference_mode():
            values = np.concatenate([model(batch).numpy() for batch in x.split(2048)])
        output = np.zeros((*mask.shape, STATES), dtype=np.float64)
        output[mask] = np.clip(values, 0, 1)
        predictions[split] = output
    return predictions
