import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from witness_data import (
    MODALITIES, PARTITIONS, SCENARIOS, TASKS, baseline_output_dir, processed_dir, read_pickle,
    row_positions, split_labels, task_labels,
)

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
    parser = argparse.ArgumentParser(description="Train WITNESS sequence baselines on the fixed ML partition.")
    parser.add_argument("--dataset", choices=SCENARIOS, default="h2h")
    parser.add_argument("--data-dir", type=Path, help="Directory containing TS sequences and label_names.pkl.")
    parser.add_argument("--split-dir", type=Path, help="ML directory containing the matching train/ and test/ partition.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--csv-dir", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive --epochs and --threads and a nonnegative 32-bit seed.")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sequence_split(data_dir, split_dir, scenario):
    metadata = read_pickle(data_dir / "label_names.pkl")
    types = np.asarray(metadata["fault_types"])[np.load(data_dir / "y_type.npy", allow_pickle=False)]
    nodes = np.load(data_dir / "y_node.npy", allow_pickle=False)
    labels = split_labels(split_dir)
    if "sample_names" in metadata:
        names = metadata["sample_names"]
        if len(names) != len(types) or set(names) != set(np.concatenate([labels[p][0] for p in PARTITIONS])):
            raise ValueError("Sequence sample IDs do not match the fixed split.")
        rows = {part: row_positions(names, labels[part][0]) for part in PARTITIONS}
    elif scenario == "h2h":
        # The published H2H cache predates explicit sequence sample IDs. Recover
        # its row order using the original preprocessing permutation, then check
        # that every fault type and node label agrees with the released partition.
        train, test = train_test_split(
            np.arange(len(types)), train_size=0.8, test_size=0.2,
            random_state=42, stratify=(types != "Normal"),
        )
        rows = {"train": train, "test": test}
        print("Using the released H2H sequence cache and its original fixed partition.")
    else:
        raise ValueError("Sequence metadata needs sample_names. Regenerate it with preprocessing.TS.preprocess.")
    for part in PARTITIONS:
        _, expected_types, expected_nodes = labels[part]
        if not (np.array_equal(types[rows[part]], expected_types)
                and np.array_equal(nodes[rows[part]], expected_nodes)):
            raise ValueError(f"Sequence labels disagree with the ML {part} partition.")
    return rows, labels, len(types)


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


def save_results(csv_dir, model_name, task_name, data_name, rows):
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{model_name}_results.csv"
    with open(csv_path, "a", encoding="utf-8") as f:
        f.write(f"# {data_name}\n")
        f.write(f"# {task_name}\n")
    pd.DataFrame(rows).to_csv(csv_path, mode="a", index=False, encoding="utf-8")


class SequenceRows(Dataset):
    """Read one row at a time from a memory-mapped sequence array."""

    def __init__(self, sequences, rows, targets):
        self.sequences = sequences
        self.rows = rows
        self.targets = targets

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = np.array(self.sequences[self.rows[index]], dtype=np.float32, copy=True)
        np.nan_to_num(row, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        np.clip(row, 0.0, 1.0, out=row)
        return torch.from_numpy(row), self.targets[index]


def fit_model(model_cls, training, output_dim, device, epochs):
    model = model_cls(training.sequences.shape[2], HIDDEN_DIM, output_dim).to(device)

    counts = np.bincount(training.targets, minlength=output_dim)
    weights = 1.0 / (counts + 1e-6)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    loader = DataLoader(
        training,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return model


def predict_model(model, device, testing):
    loader = DataLoader(testing, batch_size=BATCH_SIZE, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for bx, _ in loader:
            logits = model(bx.to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
    return np.array(preds)


def run_task(args, device, modality, model_name, sequences, indices, labels, task, csv_dir):
    by_part = {}
    for part in PARTITIONS:
        _, types, nodes = labels[part]
        positions, targets = task_labels(task, types, nodes)
        if not len(positions):
            raise ValueError(f"No {part} rows for {task}.")
        by_part[part] = indices[part][positions], targets
    classes = np.unique(by_part["train"][1])
    if len(classes) < 2 or not set(by_part["test"][1]) <= set(classes):
        raise ValueError(f"{task} needs two or more training labels and coverage of the test labels.")
    mapping = {label: i for i, label in enumerate(classes)}
    training, testing = (
        SequenceRows(sequences, rows, np.array([mapping[y] for y in targets], dtype=np.int64))
        for rows, targets in by_part.values()
    )
    print(f"\n{model_name} / {modality} / {task}: {len(training)} train, {len(testing)} test")
    set_seed(args.seed)
    model = fit_model(MODELS[model_name], training, len(classes), device, args.epochs)
    y_pred = predict_model(model, device, testing)

    print("\nTest Results")
    if task == "fault_diagnosis":
        rows = print_binary_results(testing.targets, y_pred)
    elif task == "fault_classification":
        rows = print_multiclass_type_results(testing.targets, y_pred, classes)
    else:
        rows = print_multiclass_overall_results(testing.targets, y_pred, list(range(len(classes))))
    save_results(csv_dir, model_name, task, modality, rows)


def main():
    args = parse_args()
    data_dir = args.data_dir or processed_dir(args.dataset, "TS")
    split_dir = args.split_dir or processed_dir(args.dataset, "ML")
    run_dir = baseline_output_dir("TS", args.dataset, args.seed)
    if args.epochs != EPOCHS:
        run_dir = run_dir.with_name(f"{run_dir.name}_epochs_{args.epochs}")
    csv_dir = args.csv_dir or run_dir / "csv"
    for name in args.models:
        if (csv_dir / f"{name}_results.csv").exists():
            raise FileExistsError(f"Results for {name} exist in {csv_dir}. Choose a fresh --csv-dir.")
    torch.set_num_threads(args.threads)
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    device = torch.device(("cuda" if cuda else "cpu") if args.device == "auto" else args.device)
    print(f"TS data: {data_dir}\nFixed split: {split_dir}\nDevice: {device}")
    indices, labels, total_rows = sequence_split(data_dir, split_dir, args.dataset)
    for modality in dict.fromkeys(args.modalities):
        sequences = np.load(data_dir / f"{modality}_x.npy", mmap_mode="r", allow_pickle=False)
        if sequences.ndim != 3 or len(sequences) != total_rows:
            raise ValueError(f"{modality} sequences do not match the sample metadata.")
        for model_name in dict.fromkeys(args.models):
            for task in dict.fromkeys(args.tasks):
                run_task(args, device, modality, model_name, sequences, indices, labels, task, csv_dir)


if __name__ == "__main__":
    main()
