"""Paths and sample identities for the released WITNESS benchmark."""

import hashlib
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
OUTPUTS = ROOT / "methods" / "outputs"
SCENARIOS = ("h2h", "iot", "adhoc")
MODALITIES = ("iperf", "tcpdump", "warning")
PARTITIONS = ("train", "test")
TASKS = ("fault_diagnosis", "fault_classification", "fault_localization")


def processed_dir(scenario, method):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    return DATA / scenario / "preprocess_data" / method


def baseline_output_dir(method, scenario="h2h", seed=42):
    return OUTPUTS / method / scenario / f"seed_{seed}"


def read_pickle(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Place the WITNESS release under dataset/ or specify the data directory."
        )
    with path.open("rb") as stream:
        return pickle.load(stream)


def resolve_fault_type(sample_id, fault_type, ordinal):
    """Recognize the original ad hoc archive's mislabeled LinkFailure records."""
    if fault_type == "Normal" and ordinal and str(sample_id).startswith("data_fault_LinkFailure_node_"):
        return "LinkFailure"
    return fault_type


def read_split_pickle(path):
    payload = read_pickle(path)
    needed = ("data", "faut_type", "faut_node", "feature_names", "sample_name")
    missing = set(needed) - payload.keys()
    if missing:
        raise ValueError(f"{path}: missing fields {sorted(missing)}")
    ids, types, nodes = partition_labels(payload)
    if not len(ids) or len(set(ids)) != len(ids) or not len(ids) == len(types) == len(nodes) == len(payload["data"]):
        raise ValueError(f"{path}: empty, duplicate, or misaligned sample rows")
    corrected = [resolve_fault_type(sid, label, ordinal) for sid, label, ordinal in zip(ids, types, nodes)]
    if not np.array_equal(types, corrected):
        payload["faut_type"] = corrected
        types = np.asarray(corrected)
    if not np.array_equal(types == "Normal", nodes == 0):
        raise ValueError(f"{path}: Normal labels and node-zero labels disagree")
    return payload


def read_partition(directory, partition, modality):
    path = Path(directory) / partition / f"{modality}_dataset.pkl"
    return read_split_pickle(path)


def partition_labels(payload):
    return (
        np.asarray(payload["sample_name"], dtype=str),
        np.asarray(payload["faut_type"], dtype=str),
        np.asarray(payload["faut_node"], dtype=np.int64),
    )


def split_labels(directory, modality="iperf"):
    labels = {
        part: partition_labels(read_partition(directory, part, modality)) for part in PARTITIONS
    }
    if set(labels["train"][0]) & set(labels["test"][0]):
        raise ValueError("Train and test contain overlapping sample IDs")
    return labels


def row_positions(sample_ids, requested_ids):
    by_id = {str(sample_id): i for i, sample_id in enumerate(sample_ids)}
    if len(by_id) != len(sample_ids):
        raise ValueError("Sample IDs must be unique")
    try:
        return np.asarray([by_id[str(sample_id)] for sample_id in requested_ids], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Sample ID missing from input: {exc.args[0]}") from exc


def sample_hash(sample_id):
    return hashlib.sha256(str(sample_id).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def task_labels(task, types, nodes):
    """Select rows within a partition, keeping the original evaluation populations."""
    if task == "fault_diagnosis":
        return np.arange(len(types)), (types != "Normal").astype(np.int64)
    if task == "fault_classification":
        indices = np.flatnonzero(types != "Normal")
        return indices, types[indices]
    if task == "fault_localization":
        indices = np.flatnonzero(nodes != 0)
        return indices, nodes[indices]
    raise ValueError(f"Unknown task: {task}")
