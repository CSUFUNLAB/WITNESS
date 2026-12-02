"""Construct fixed-size sequences using statistics from the training partition."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from witness_data import (
    DATA, MODALITIES as DATA_TYPES, OUTPUTS, PARTITIONS, SCENARIOS, processed_dir,
    read_pickle, resolve_fault_type, row_positions, split_labels,
)


def get_aligned_data(df_dict, target_len, col_names):
    dfs = [df for df in df_dict.values() if isinstance(df, pd.DataFrame) and not df.empty]
    if not dfs:
        return np.zeros((target_len, len(col_names)), dtype=np.float32)

    combined_df = pd.concat(dfs, axis=0, ignore_index=True)
    combined_df = combined_df.select_dtypes(include=[np.number]).copy()

    for col in col_names:
        if col not in combined_df.columns:
            combined_df[col] = 0.0

    combined_df = combined_df[col_names].fillna(0.0)
    feat_array = combined_df.to_numpy(dtype=np.float32)
    curr_rows = feat_array.shape[0]

    if curr_rows >= target_len:
        return feat_array[-target_len:, :]

    padding = np.zeros((target_len - curr_rows, len(col_names)), dtype=np.float32)
    return np.vstack([padding, feat_array])


def scan_specs(samples):
    col_specs = {dt: set() for dt in DATA_TYPES}
    length_stats = {dt: [] for dt in DATA_TYPES}
    for sample in samples:
        for node_feats in sample["data"].values():
            for dt in DATA_TYPES:
                df_dict = node_feats.get(dt, {})
                rows = sum(len(df) for df in df_dict.values() if isinstance(df, pd.DataFrame))
                length_stats[dt].append(rows)
                for df in df_dict.values():
                    if isinstance(df, pd.DataFrame):
                        col_specs[dt].update(df.select_dtypes(include=[np.number]).columns)
    specs = {dt: sorted(col_specs[dt]) for dt in DATA_TYPES}
    lengths = {
        dt: max(1, int(np.mean(length_stats[dt]))) if length_stats[dt] else 1
        for dt in DATA_TYPES
    }
    lengths["warning"] = 10
    return specs, lengths


def extract_single_labels(lbl_df):
    pos = np.argwhere(lbl_df.values == 1)
    if len(pos) == 0:
        return 0, 0
    return int(pos[0][0]), int(pos[0][1] + 1)


def extract_labels(f_data):
    fault_type_id, fallback_node_id = extract_single_labels(f_data["fault_label"])
    fault_node_ordinal = f_data.get("fault_node_ordinal")
    if fault_node_ordinal is not None:
        try:
            return fault_type_id, int(fault_node_ordinal)
        except (TypeError, ValueError):
            pass
    return fault_type_id, fallback_node_id


def get_node_features(node_dict, node_id):
    keys = [node_id, str(node_id)]
    try:
        keys.append(int(node_id))
    except (TypeError, ValueError):
        pass

    for key in keys:
        if key in node_dict:
            return node_dict[key]
    return {}


def write_sequences(samples, specs, lengths, node_names, save_dir):
    for modality in DATA_TYPES:
        columns = specs[modality]
        length = lengths[modality]
        shape = (len(samples), length, len(columns) * len(node_names))
        if shape[2] == 0:
            raise ValueError(f"No training feature columns for {modality}.")
        array = np.lib.format.open_memmap(
            save_dir / f"concat_{modality}_x.npy", mode="w+", dtype=np.float32, shape=shape,
        )
        for i, sample in enumerate(samples):
            array[i] = np.concatenate([
                get_aligned_data(get_node_features(sample["data"], node).get(modality, {}), length, columns)
                for node in node_names
            ], axis=1)
        array.flush()
        print(f"{modality}: {shape}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SCENARIOS, default="h2h")
    parser.add_argument("--input-pkl", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()
    source = args.input_pkl or DATA / args.dataset / "network_data_anonymized.pkl"
    split_dir = args.split_dir or processed_dir(args.dataset, "ML")
    save_dir = args.save_dir or OUTPUTS / "preprocessing" / args.dataset / "TS"
    if save_dir.exists() and any(save_dir.iterdir()):
        raise FileExistsError(f"{save_dir} is not empty. Choose a fresh --save-dir.")
    fixed = split_labels(split_dir)
    entries = read_pickle(source)["data"]
    entries = [
        (f"data_{group}_index_{index}", sample)
        for group, group_samples in entries.items()
        for index, sample in group_samples.items()
    ]
    if not entries:
        raise ValueError(f"No samples in {source}.")
    names, samples = zip(*entries)
    if set(names) != (set(fixed["train"][0]) | set(fixed["test"][0])):
        raise ValueError("The input pickle and the fixed split contain different sample IDs.")
    rows = {part: row_positions(names, fixed[part][0]) for part in PARTITIONS}
    labels = samples[0]["fault_label"]
    fault_types = labels.index.to_list()
    node_names = [str(name) for name in labels.columns]
    sample_types, sample_nodes = [], []
    for name, sample in zip(names, samples):
        type_index, ordinal = extract_labels(sample)
        fault_type = sample["fault_label"].index[type_index]
        sample_types.append(resolve_fault_type(name, fault_type, ordinal))
        sample_nodes.append(ordinal)
    fault_types.extend(sorted(set(sample_types) - set(fault_types)))
    type_to_id = {fault: i for i, fault in enumerate(fault_types)}
    y_type = np.asarray([type_to_id[fault] for fault in sample_types], dtype=np.int64)
    y_node = np.asarray(sample_nodes, dtype=np.int64)
    for part in PARTITIONS:
        _, types, nodes = fixed[part]
        if not (np.array_equal(np.asarray(fault_types)[y_type[rows[part]]], types)
                and np.array_equal(y_node[rows[part]], nodes)):
            raise ValueError(f"Sequence labels disagree with the ML {part} partition.")
    specs, lengths = scan_specs(samples[i] for i in rows["train"])
    save_dir.mkdir(parents=True, exist_ok=True)
    write_sequences(samples, specs, lengths, node_names, save_dir)
    np.save(save_dir / "y_type.npy", y_type)
    np.save(save_dir / "y_node.npy", y_node)
    metadata = {
        "fault_types": fault_types,
        "node_names": ["None"] + node_names,
        "sample_names": list(names),
        "train_indices": rows["train"].tolist(),
        "sequence_meta": {
            dt: {
                "target_len": lengths[dt], "feature_names": specs[dt],
                "per_node_feature_dim": len(specs[dt]), "node_count": len(node_names),
                "input_dim": len(specs[dt]) * len(node_names),
            }
            for dt in DATA_TYPES
        },
    }
    with (save_dir / "label_names.pkl").open("xb") as stream:
        pickle.dump(metadata, stream)
    print(f"Sequence concatenation saved to {save_dir}")


if __name__ == "__main__":
    main()
