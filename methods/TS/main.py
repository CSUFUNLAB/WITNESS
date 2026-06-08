import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET = "h2h"
CSV_DIR = SCRIPT_DIR / "csv"
PNG_DIR = SCRIPT_DIR / "png"
DATASETS = ["iperf", "tcpdump", "warning"]
SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        _, (h_n, _) = self.rnn(x)
        out = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.fc(out)


class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        _, h_n = self.rnn(x)
        out = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.fc(out)


class CNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


MODELS = {
    "LSTM": LSTMModel,
    "GRU": GRUModel,
    "CNN": CNNModel,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Dataset directory name under dataset/. Example: h2h or iot.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing TS preprocessed numpy files. Defaults to "
            "dataset/<dataset>/preprocess_data/TS."
        ),
    )
    return parser.parse_args()


def resolve_data_dir(args):
    if args.data_dir is not None:
        return args.data_dir
    return DATASET_ROOT / args.dataset / "preprocess_data" / "TS"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_labels(data_dir):
    with open(data_dir / "label_names.pkl", "rb") as f:
        names_map = pickle.load(f)
    return names_map["fault_types"], names_map["node_names"]


def ensure_output_dirs():
    CSV_DIR.mkdir(exist_ok=True)
    PNG_DIR.mkdir(exist_ok=True)


def clear_result_files():
    ensure_output_dirs()
    for path in CSV_DIR.glob("*_results.csv"):
        path.unlink()


def load_dataset(data_dir, name):
    X = np.load(data_dir / f"{name}_x.npy")
    y_type = np.load(data_dir / "y_type.npy")
    y_node = np.load(data_dir / "y_node.npy")
    return X, y_type, y_node


def metric_row(y_true, y_pred, labels, average):
    return {
        "precision": precision_score(y_true, y_pred, labels=labels, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, labels=labels, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, labels=labels, average=average, zero_division=0),
    }


def print_binary_results(y_true, y_pred):
    metrics = metric_row(y_true, y_pred, labels=[1], average="binary")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:   {metrics['recall']:.4f}")
    print(f"F1:       {metrics['f1']:.4f}")
    return [dict(label="overall", **metrics)]


def print_multiclass_type_results(y_true, y_pred, target_names):
    rows = []
    print(f"{'Label':25} | Precision | Recall | F1")
    print("-" * 55)
    for idx, name in enumerate(target_names):
        yt = (y_true == idx).astype(int)
        yp = (y_pred == idx).astype(int)
        metrics = metric_row(yt, yp, labels=[1], average="binary")
        print(f"{name:25} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f}")
        rows.append(dict(label=name, **metrics))

    overall = metric_row(y_true, y_pred, labels=list(range(len(target_names))), average="macro")
    print("-" * 55)
    print(f"{'overall':25} | {overall['precision']:.4f} | {overall['recall']:.4f} | {overall['f1']:.4f}")
    rows.append(dict(label="overall", **overall))
    return rows


def print_multiclass_overall_results(y_true, y_pred, labels):
    metrics = metric_row(y_true, y_pred, labels=labels, average="macro")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:   {metrics['recall']:.4f}")
    print(f"F1:       {metrics['f1']:.4f}")
    return [dict(label="overall", **metrics)]


def save_results(model_name, task_name, data_name, rows):
    ensure_output_dirs()
    csv_path = CSV_DIR / f"{model_name.replace(' ', '_')}_results.csv"
    with open(csv_path, "a", encoding="utf-8") as f:
        f.write(f"# {data_name}\n")
        f.write(f"# {task_name}\n")
    pd.DataFrame(rows).to_csv(csv_path, mode="a", index=False, encoding="utf-8")


def prepare_task_data(task_name, X, type_labels, node_labels, fault_type_names, node_names):
    if task_name == "fault_diagnosis":
        y = np.where(type_labels == 0, 0, 1)
        target_names = ["Normal", "Fault"]
        metric_labels = [0, 1]
        stratify = y
    elif task_name == "fault_classification":
        mask = type_labels != 0
        X = X[mask]
        raw_y = type_labels[mask]
        target_names = [fault_type_names[i] for i in sorted(np.unique(raw_y).tolist())]
        label_to_id = {label: idx for idx, label in enumerate(sorted(np.unique(raw_y).tolist()))}
        y = np.array([label_to_id[label] for label in raw_y], dtype=int)
        metric_labels = list(range(len(target_names)))
        stratify = y
    elif task_name == "fault_localization":
        mask = node_labels != 0
        X = X[mask]
        raw_y = node_labels[mask]
        uniq = sorted(np.unique(raw_y).tolist())
        target_names = [node_names[i] for i in uniq]
        label_to_id = {label: idx for idx, label in enumerate(uniq)}
        y = np.array([label_to_id[label] for label in raw_y], dtype=int)
        metric_labels = list(range(len(target_names)))
        stratify = y
    else:
        raise ValueError(task_name)

    return X, y, target_names, metric_labels, stratify


def prepare_sequences(X_train, X_test):
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=1.0, neginf=0.0)
    X_train = np.clip(X_train, 0.0, 1.0)
    X_test = np.clip(X_test, 0.0, 1.0)
    return X_train.astype(np.float32), X_test.astype(np.float32)


def fit_model(model_cls, X_train, y_train, output_dim):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = model_cls(X_train.shape[2], HIDDEN_DIM, output_dim).to(device)

    counts = np.bincount(y_train, minlength=output_dim)
    weights = 1.0 / (counts + 1e-6)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model.train()
    for _ in range(EPOCHS):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return model, device


def predict_model(model, device, X_test):
    loader = DataLoader(TensorDataset(torch.tensor(X_test)), batch_size=BATCH_SIZE, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for (bx,) in loader:
            logits = model(bx.to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
    return np.array(preds)


def run_task(dataset_name, model_name, model_cls, X, y_type, y_node, fault_type_names, node_names, task_name, title):
    X_task, y_task, target_names, metric_labels, stratify = prepare_task_data(
        task_name, X, y_type, y_node, fault_type_names, node_names
    )

    print(f"\nTask: {title}")
    print("Samples:", X_task.shape[0])
    print("Sequence Length:", X_task.shape[1])
    print("Input Dim:", X_task.shape[2])

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_task, y_task, test_size=0.2, random_state=SEED, stratify=stratify
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_task, y_task, test_size=0.2, random_state=SEED, stratify=None
        )

    X_tr, X_te = prepare_sequences(X_tr, X_te)
    model, device = fit_model(model_cls, X_tr, y_tr, len(metric_labels))
    y_pred = predict_model(model, device, X_te)

    print("\nTest Results")
    if task_name == "fault_diagnosis":
        rows = print_binary_results(y_te, y_pred)
    elif task_name == "fault_classification":
        rows = print_multiclass_type_results(y_te, y_pred, target_names)
    else:
        rows = print_multiclass_overall_results(y_te, y_pred, metric_labels)

    save_results(model_name, task_name, dataset_name, rows)


def main():
    args = parse_args()
    data_dir = resolve_data_dir(args)
    set_seed(SEED)
    ensure_output_dirs()
    clear_result_files()
    fault_type_names, node_names = load_labels(data_dir)
    print(f"TS data dir: {data_dir.resolve()}")

    for model_name, model_cls in MODELS.items():
        for dataset_name in DATASETS:
            X, y_type, y_node = load_dataset(data_dir, dataset_name)
            print(f"\n{'=' * 65}\nDataset: {dataset_name}\n{'=' * 65}")
            print(f"\nModel: {model_name}")

            run_task(dataset_name, model_name, model_cls, X, y_type, y_node, fault_type_names, node_names, "fault_diagnosis", "Fault Diagnosis")
            run_task(dataset_name, model_name, model_cls, X, y_type, y_node, fault_type_names, node_names, "fault_classification", "Fault Classification")
            run_task(dataset_name, model_name, model_cls, X, y_type, y_node, fault_type_names, node_names, "fault_localization", "Fault Localization")


if __name__ == "__main__":
    main()
