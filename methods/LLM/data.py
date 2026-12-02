"""Load per-node benchmark observations and align saved state scores by sample ID."""

from pathlib import Path

import numpy as np

from witness_data import (
    MODALITIES, PARTITIONS, partition_labels, read_partition, row_positions, sample_hash,
)

ASSETS = Path(__file__).resolve().parent / "assets"
FAMILIES = ("gemini", "gpt", "llama", "qwen")
NODES = 8
STATES = 10


def read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_split(directory, layout=ASSETS / "h2h_layout.npz", partitions=PARTITIONS):
    data = {}
    fields = {}
    fallback = None
    for part in partitions:
        payload = {name: read_partition(directory, part, name) for name in MODALITIES}
        ids, types, nodes = partition_labels(payload["iperf"])
        order = np.argsort(ids)
        ids, types, nodes = ids[order], types[order], nodes[order]
        hashed = np.asarray([sample_hash(sid) for sid in ids])
        explicit = []
        values = {}
        for name in MODALITIES:
            source = payload[name]
            order = row_positions(source["sample_name"], ids)
            _, source_types, source_nodes = partition_labels(source)
            if (len(order) != len(source_types) or not np.array_equal(source_types[order], types)
                    or not np.array_equal(source_nodes[order], nodes)):
                raise ValueError(f"{name} labels do not match iperf in {part}.")
            names = tuple(map(str, source["feature_names"]))
            if name in fields and fields[name] != names:
                raise ValueError(f"{name} feature columns differ across train and test.")
            fields[name] = names
            values[name] = np.asarray(source["data"], dtype=np.float32)[order].reshape(len(ids), NODES, len(names))
            if "real_node_mask" in source:
                explicit.append(np.asarray(source["real_node_mask"], dtype=bool)[order])
        if explicit:
            mask = explicit[0]
            if any(not np.array_equal(mask, other) for other in explicit[1:]):
                raise ValueError(f"Real-node masks disagree across modalities in {part}.")
        else:
            if fallback is None:
                fallback = read_archive(layout)
            positions = row_positions(fallback[f"{part}_ids"], hashed)
            mask = fallback[f"{part}_real_mask"][positions].astype(bool)
        if mask.shape != (len(ids), NODES) or not mask.any(axis=1).all():
            raise ValueError(f"{part}: invalid real-node mask.")
        # Keep fault labels separate from observation tensors and masks.
        data[part] = {"ids": ids, "hashes": hashed, "types": types, "nodes": nodes,
                      "observations": values, "mask": mask}
    if len(data) == 2 and set(data["train"]["ids"]) & set(data["test"]["ids"]):
        raise ValueError("Train and test sample IDs overlap.")
    return data, fields


def load_scores(path, cell=None):
    prefix = f"{cell}_" if cell else ""
    with np.load(path, allow_pickle=False) as archive:
        keys = [key for key in archive.files if key.startswith(prefix)]
        rows = {key.removeprefix(prefix): archive[key] for key in keys}
    ids, scores = rows["ids"], rows["scores"]
    if len(ids) != len(set(ids)) or scores.shape != (len(ids), NODES, STATES):
        raise ValueError(f"{path}: duplicate IDs or incorrectly shaped node scores.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"{path}: node scores must be finite and within [0, 1].")
    return rows
