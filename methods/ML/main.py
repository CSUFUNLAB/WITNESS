import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from methods.ML.models.knn import KNNModel
from methods.ML.models.lr import LRModel
from methods.ML.models.mlp import MLPModel
from methods.ML.models.rf import RFModel
from methods.ML.models.svn import SVMModel
from witness_data import MODALITIES, SCENARIOS, TASKS, baseline_output_dir, processed_dir, read_split_pickle

MODELS = {
    "k-Nearest Neighbors": KNNModel,
    "Logistic Regression": LRModel,
    "Multilayer Perceptron": MLPModel,
    "Random Forest": RFModel,
    "Support Vector Machine": SVMModel,
}
MODEL_NAMES = dict(zip(("KNN", "LR", "MLP", "RF", "SVM"), MODELS))
CSV_DIR = baseline_output_dir("NORMAL") / "csv"
PNG_DIR = CSV_DIR.parent / "png"


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def make_model(model_cls, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model_cls()
    if model_cls is RFModel:
        model.model.set_params(random_state=seed)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Run the conventional WITNESS baselines on a fixed split.")
    parser.add_argument("--dataset", choices=SCENARIOS, default="h2h")
    parser.add_argument("--data-dir", type=Path, help="Directory containing train/ and test/ modality pickles.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2, help="Number of PyTorch CPU threads.")
    parser.add_argument(
        "--train-size",
        type=float,
        default=1.0,
        help="Fraction of the pre-split training set to use.",
    )
    parser.add_argument("--csv-dir", type=Path)
    parser.add_argument("--png-dir", type=Path)
    parser.add_argument(
        "--end-to-end-classification-only",
        action="store_true",
        help="Only run the detection/classification cascade.",
    )
    args = parser.parse_args()
    if not 0 < args.train_size <= 1 or not 0 <= args.seed < 2**32 or args.threads < 1:
        parser.error("Use 0 < --train-size <= 1, a nonnegative 32-bit seed, and positive --threads.")
    return args


def ensure_output_dirs():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)


def check_output_files(model_names):
    for model_name in model_names:
        path = CSV_DIR / f"{model_name.replace(' ', '_')}_results.csv"
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a fresh --csv-dir.")


def load_dataset_payload(path):
    return read_split_pickle(path)


def vectorize_samples(X_raw, max_len):
    ensure(len(X_raw) > 0, "Dataset has no samples.")
    return np.nan_to_num(
        np.array([np.pad(x, (0, max_len - len(x)))[:max_len] for x in X_raw]),
        nan=0.0,
    )


def load_dataset(path):
    data = load_dataset_payload(path)
    X_raw = data["data"]
    max_len = max(len(x) for x in X_raw)
    X = vectorize_samples(X_raw, max_len)

    type_labels = list(data["faut_type"])
    node_labels = [int(value) for value in data["faut_node"]]

    all_fault_types = sorted({label for label in type_labels if label != "Normal"})
    all_fault_nodes = sorted({label for label in node_labels if label != 0})
    return X, np.array(type_labels), np.array(node_labels), all_fault_types, all_fault_nodes


def load_dataset_pair(paths):
    train_data = load_dataset_payload(paths["train"])
    test_data = load_dataset_payload(paths["test"])

    train_raw = train_data["data"]
    test_raw = test_data["data"]
    train_ids, test_ids = train_data["sample_name"], test_data["sample_name"]
    ensure(len(set(train_ids)) == len(train_ids) and len(set(test_ids)) == len(test_ids),
           "Duplicate sample IDs.")
    ensure(not set(train_ids) & set(test_ids), "Train and test IDs overlap.")
    ensure(list(train_data["feature_names"]) == list(test_data["feature_names"]), "Train/test feature names differ.")
    max_len = max(map(len, train_raw))
    ensure(max(map(len, test_raw)) <= max_len, "A test vector is wider than the training representation.")

    X_train = vectorize_samples(train_raw, max_len)
    X_test = vectorize_samples(test_raw, max_len)
    train_type_labels = np.array(list(train_data["faut_type"]))
    test_type_labels = np.array(list(test_data["faut_type"]))
    train_node_labels = np.array([int(value) for value in train_data["faut_node"]])
    test_node_labels = np.array([int(value) for value in test_data["faut_node"]])

    return X_train, train_type_labels, train_node_labels, X_test, test_type_labels, test_node_labels


def align_text(text, width):
    s = str(text)
    cn = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    return s.ljust(width - cn)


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


def print_multiclass_type_results(y_true, y_pred, target_names, overall_label_indices=None):
    col1_w = 25
    print(f"{align_text('Label', col1_w)} | Precision | Recall | F1")
    print("-" * (col1_w + 28))

    rows = []
    for idx, name in enumerate(target_names):
        yt = (y_true == idx).astype(int)
        yp = (y_pred == idx).astype(int)
        metrics = metric_row(yt, yp, labels=[1], average="binary")
        print(
            f"{align_text(name, col1_w)} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f}"
        )
        rows.append(dict(label=name, **metrics))

    if overall_label_indices is None:
        overall_label_indices = list(range(len(target_names)))
    overall = metric_row(y_true, y_pred, labels=overall_label_indices, average="macro")
    print("-" * (col1_w + 28))
    print(
        f"{align_text('overall', col1_w)} | "
        f"{overall['precision']:.4f} | {overall['recall']:.4f} | {overall['f1']:.4f}"
    )
    rows.append(dict(label="overall", **overall))
    return rows


def print_multiclass_overall_results(y_true, y_pred, labels):
    metrics = metric_row(y_true, y_pred, labels=labels, average="macro")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:   {metrics['recall']:.4f}")
    print(f"F1:       {metrics['f1']:.4f}")
    return [dict(label="overall", **metrics)]


def print_latex_end_to_end_summary(summary_rows):
    if not summary_rows:
        return

    model_display = {
        "Logistic Regression": "LR",
        "Multilayer Perceptron": "MLP",
        "Random Forest": "RF",
        "Support Vector Machine": "SVM",
        "k-Nearest Neighbors": "KNN",
        "k Nearest Neighbors": "KNN",
    }
    dataset_display = {
        "iperf": "Metrics",
        "tcpdump": "Traces",
        "warning": "Events",
    }
    data_order = list(DATA_FILES.keys())
    model_order = list(MODELS.keys())
    by_model_dataset = {
        (row["model_name"], row["data_name"]): row
        for row in summary_rows
    }

    header_parts = ["\\textbf{Method}"]
    for data_name in data_order:
        display = dataset_display.get(data_name, data_name)
        header_parts.append(f"\\textbf{{{display}}} (P/R/F)")

    print("\nLaTeX end-to-end classification rows:")
    print("\t" + " & ".join(header_parts) + r"\\")
    print("\t\t\\midrule")
    for model_name in model_order:
        if not any((model_name, data_name) in by_model_dataset for data_name in data_order):
            continue
        parts = [model_display.get(model_name, model_name)]
        for data_name in data_order:
            row = by_model_dataset.get((model_name, data_name))
            if row is None:
                parts.append("--")
                continue
            parts.append(
                f"{row['precision']:.2f} / {row['recall']:.2f} / {row['f1']:.2f}"
            )
        print("\t\t" + "  & ".join(parts) + r" \\")


def save_results(model_name, task_name, data_name, rows):
    ensure_output_dirs()
    safe_model_name = model_name.replace(" ", "_").replace("-", "_")
    csv_path = CSV_DIR / f"{safe_model_name}_results.csv"

    with open(csv_path, "a", encoding="utf-8") as f:
        f.write(f"# {data_name}\n")
        f.write(f"# {task_name}\n")

    pd.DataFrame(rows).to_csv(csv_path, mode="a", index=False, encoding="utf-8")


def prepare_task_data(task_name, X, type_labels, node_labels):
    if task_name == "fault_diagnosis":
        y = np.where(type_labels == "Normal", 0, 1)
        target_names = ["Normal", "Fault"]
        metric_labels = [0, 1]
        stratify = y
    elif task_name == "fault_classification":
        mask = type_labels != "Normal"
        X = X[mask]
        raw_y = type_labels[mask]
        target_names = sorted(np.unique(raw_y).tolist())
        label_to_id = {label: idx for idx, label in enumerate(target_names)}
        y = np.array([label_to_id[label] for label in raw_y], dtype=int)
        metric_labels = list(range(len(target_names)))
        stratify = y
    elif task_name == "fault_localization":
        mask = node_labels != 0
        X = X[mask]
        raw_y = node_labels[mask]
        target_names = sorted(np.unique(raw_y).tolist())
        label_to_id = {label: idx for idx, label in enumerate(target_names)}
        y = np.array([label_to_id[label] for label in raw_y], dtype=int)
        metric_labels = list(range(len(target_names)))
        stratify = y
    else:
        raise ValueError(f"Unknown task: {task_name}")

    return X, y, target_names, metric_labels, stratify


def encode_with_train_labels(raw_train, raw_test):
    target_names = sorted(np.unique(raw_train).tolist())
    label_to_id = {label: idx for idx, label in enumerate(target_names)}
    missing = sorted(set(raw_test) - set(label_to_id))
    ensure(
        not missing,
        f"Test labels are missing from train labels and cannot be evaluated: {missing}",
    )
    y_train = np.array([label_to_id[label] for label in raw_train], dtype=int)
    y_test = np.array([label_to_id[label] for label in raw_test], dtype=int)
    return y_train, y_test, target_names


def prepare_task_split(task_name, X_train, train_type_labels, train_node_labels, X_test, test_type_labels, test_node_labels):
    if task_name == "fault_diagnosis":
        y_train = np.where(train_type_labels == "Normal", 0, 1)
        y_test = np.where(test_type_labels == "Normal", 0, 1)
        target_names = ["Normal", "Fault"]
        metric_labels = [0, 1]
    elif task_name == "fault_classification":
        train_mask = train_type_labels != "Normal"
        test_mask = test_type_labels != "Normal"
        X_train = X_train[train_mask]
        X_test = X_test[test_mask]
        y_train, y_test, target_names = encode_with_train_labels(
            train_type_labels[train_mask],
            test_type_labels[test_mask],
        )
        metric_labels = list(range(len(target_names)))
    elif task_name == "fault_localization":
        train_mask = train_node_labels != 0
        test_mask = test_node_labels != 0
        X_train = X_train[train_mask]
        X_test = X_test[test_mask]
        y_train, y_test, target_names = encode_with_train_labels(
            train_node_labels[train_mask],
            test_node_labels[test_mask],
        )
        metric_labels = list(range(len(target_names)))
    else:
        raise ValueError(f"Unknown task: {task_name}")

    return X_train, y_train, X_test, y_test, target_names, metric_labels


def subsample_training_data(X_tr, y_tr, train_size, random_state):
    if train_size >= 1.0:
        return X_tr, y_tr

    try:
        X_sub, _, y_sub, _ = train_test_split(
            X_tr,
            y_tr,
            train_size=train_size,
            random_state=random_state,
            stratify=y_tr,
        )
    except ValueError:
        X_sub, _, y_sub, _ = train_test_split(
            X_tr,
            y_tr,
            train_size=train_size,
            random_state=random_state,
            stratify=None,
        )

    return X_sub, y_sub


def run_task(
    X_train,
    train_type_labels,
    train_node_labels,
    X_test,
    test_type_labels,
    test_node_labels,
    model_cls,
    title,
    task_name,
    data_name,
    model_name,
    train_size,
    seed=42,
):
    X_tr, y_tr, X_te, y_te, target_names, metric_labels = prepare_task_split(
        task_name,
        X_train,
        train_type_labels,
        train_node_labels,
        X_test,
        test_type_labels,
        test_node_labels,
    )

    print(f"\nTask: {title}")
    print("Train samples:", X_tr.shape[0])
    print("Test samples:", X_te.shape[0])
    print("Features:", X_tr.shape[1])
    X_tr, y_tr = subsample_training_data(X_tr, y_tr, train_size, seed)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    model = make_model(model_cls, seed)
    model.fit(X_tr, y_tr)
    y_pred_te = model.predict(X_te)

    print("\nTest Results")
    if task_name == "fault_diagnosis":
        rows = print_binary_results(y_te, y_pred_te)
    elif task_name == "fault_classification":
        rows = print_multiclass_type_results(y_te, y_pred_te, target_names)
    else:
        rows = print_multiclass_overall_results(y_te, y_pred_te, metric_labels)

    save_results(model_name, task_name, data_name, rows)


def run_end_to_end_classification(
    X_train,
    train_type_labels,
    X_test,
    test_type_labels,
    model_cls,
    data_name,
    model_name,
    train_size,
    seed=42,
):
    fault_type_names = sorted({label for label in train_type_labels if label != "Normal"})
    missing = sorted({label for label in test_type_labels if label != "Normal"} - set(fault_type_names))
    ensure(
        not missing,
        f"Test fault labels are missing from train labels and cannot be evaluated: {missing}",
    )
    target_names = ["Normal"] + fault_type_names
    label_to_id = {label: idx for idx, label in enumerate(target_names)}
    train_y_type = np.array([label_to_id[label] for label in train_type_labels], dtype=int)
    test_y_type = np.array([label_to_id[label] for label in test_type_labels], dtype=int)
    train_y_diagnosis = np.where(train_type_labels == "Normal", 0, 1)
    print("\nTask: End-to-End Fault Classification")
    print("Train samples:", X_train.shape[0])
    print("Test samples:", X_test.shape[0])
    print("Features:", X_train.shape[1])
    print("Classes:", ", ".join(target_names))

    X_tr_diag, diag_train = subsample_training_data(
        X_train,
        train_y_diagnosis,
        train_size,
        seed,
    )
    test_fault_indices = np.flatnonzero(test_type_labels != "Normal")
    type_te = test_y_type[test_fault_indices]

    diagnosis_scaler = StandardScaler()
    X_tr_diag = diagnosis_scaler.fit_transform(X_tr_diag)
    X_te_diag = diagnosis_scaler.transform(X_test[test_fault_indices])

    diagnosis_model = make_model(model_cls, seed)
    diagnosis_model.fit(X_tr_diag, diag_train)
    diag_pred = diagnosis_model.predict(X_te_diag)

    train_fault_indices = np.flatnonzero(train_type_labels != "Normal")
    y_tr_cls = train_y_type[train_fault_indices] - 1
    X_tr_cls_raw = X_train[train_fault_indices]
    X_tr_cls_raw, y_tr_cls = subsample_training_data(
        X_tr_cls_raw,
        y_tr_cls,
        train_size,
        seed,
    )
    ensure(
        len(X_tr_cls_raw) > 0,
        "End-to-end classification requires at least one fault sample in the training split.",
    )
    classification_scaler = StandardScaler()
    X_tr_cls = classification_scaler.fit_transform(X_tr_cls_raw)

    classification_model = make_model(model_cls, seed)
    classification_model.fit(X_tr_cls, y_tr_cls)

    y_pred_e2e = np.zeros_like(type_te)
    detected_fault_mask = diag_pred == 1
    if detected_fault_mask.any():
        X_te_cls = classification_scaler.transform(X_test[test_fault_indices][detected_fault_mask])
        fault_type_pred = classification_model.predict(X_te_cls)
        y_pred_e2e[detected_fault_mask] = fault_type_pred + 1

    print("\nTest Results")
    rows = print_multiclass_type_results(
        type_te,
        y_pred_e2e,
        target_names,
        overall_label_indices=list(range(1, len(target_names))),
    )
    save_results(model_name, "end_to_end_fault_classification", data_name, rows)
    overall = next(row for row in rows if row["label"] == "overall")
    return {
        "model_name": model_name,
        "data_name": data_name,
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
    }


def main():
    args = parse_args()
    global CSV_DIR, PNG_DIR
    output = baseline_output_dir("NORMAL", args.dataset, args.seed)
    CSV_DIR = args.csv_dir or output / "csv"
    PNG_DIR = args.png_dir or CSV_DIR.with_name("png")
    data_dir = args.data_dir or processed_dir(args.dataset, "ML")
    model_names = [MODEL_NAMES[name] for name in dict.fromkeys(args.models)]
    check_output_files(model_names)
    torch.set_num_threads(args.threads)
    end_to_end_summary_rows = []
    for data_name in dict.fromkeys(args.modalities):
        paths = {part: data_dir / part / f"{data_name}_dataset.pkl" for part in ("train", "test")}
        X_train, train_type_labels, train_node_labels, X_test, test_type_labels, test_node_labels = load_dataset_pair(paths)
        for model_name in model_names:
            model_cls = MODELS[model_name]
            print(f"\n{'=' * 65}\nDataset: {data_name}\nTrain: {paths['train'].resolve()}\nTest:  {paths['test'].resolve()}\n{'=' * 65}")
            print(f"\nModel: {model_name}")

            if args.end_to_end_classification_only:
                summary_row = run_end_to_end_classification(
                    X_train,
                    train_type_labels,
                    X_test,
                    test_type_labels,
                    model_cls,
                    data_name,
                    model_name,
                    args.train_size,
                    args.seed,
                )
                end_to_end_summary_rows.append(summary_row)
                continue

            for task in dict.fromkeys(args.tasks):
                run_task(
                    X_train, train_type_labels, train_node_labels,
                    X_test, test_type_labels, test_node_labels, model_cls,
                    task.replace("_", " ").title(), task, data_name, model_name, args.train_size, args.seed
                )

    if args.end_to_end_classification_only:
        print_latex_end_to_end_summary(end_to_end_summary_rows)


if __name__ == "__main__":
    main()
