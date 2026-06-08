import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET = "h2h"
DEFAULT_INPUT_FILE_NAME = "network_data_anonymized.pkl"
DATA_TYPES = ["iperf", "tcpdump", "warning"]


def dataset_root(dataset_name):
    return DATASET_ROOT / dataset_name


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Dataset directory name under dataset/. Example: h2h or iot.",
    )
    parser.add_argument(
        "--input-pkl",
        type=Path,
        default=None,
        help=(
            "Path to input network data pickle. Defaults to "
            "dataset/<dataset>/network_data_anonymized.pkl."
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help=(
            "Directory for generated TS numpy files. Defaults to "
            "dataset/<dataset>/preprocess_data/TS."
        ),
    )
    return parser.parse_args()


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
    fault_type_names = []
    node_id_names = []
    first_sample = True

    for _, s_val in samples.items():
        for _, f_data in s_val.items():
            lbl_df = f_data["fault_label"]
            if first_sample:
                fault_type_names = lbl_df.index.tolist()
                node_id_names = [str(c) for c in lbl_df.columns.tolist()]
                first_sample = False

            for _, node_feats in f_data["data"].items():
                for dt in DATA_TYPES:
                    df_dict = node_feats.get(dt, {})
                    rows = sum(len(df) for df in df_dict.values() if isinstance(df, pd.DataFrame))
                    length_stats[dt].append(rows)
                    for df in df_dict.values():
                        if isinstance(df, pd.DataFrame):
                            col_specs[dt].update(df.select_dtypes(include=[np.number]).columns.tolist())

    target_specs = {dt: sorted(col_specs[dt]) for dt in DATA_TYPES}
    target_lens = {
        dt: max(1, int(np.mean(length_stats[dt]))) if length_stats[dt] else 10
        for dt in DATA_TYPES
    }
    target_lens["warning"] = 10
    return target_specs, target_lens, fault_type_names, node_id_names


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


def build_sequences(samples, target_specs, target_lens, node_id_names):
    concatenated_features = {dt: [] for dt in DATA_TYPES}
    label_types = []
    label_nodes = []

    for _, s_val in samples.items():
        for _, f_data in s_val.items():
            fault_type_id, fault_node_id = extract_labels(f_data)
            label_types.append(fault_type_id)
            label_nodes.append(fault_node_id)

            for dt in DATA_TYPES:
                node_sequences = []
                node_dict = f_data["data"]
                for node_id in node_id_names:
                    node_dt = get_node_features(node_dict, node_id).get(dt, {})
                    node_seq = get_aligned_data(node_dt, target_lens[dt], target_specs[dt])
                    node_sequences.append(node_seq)

                sample_seq = np.concatenate(node_sequences, axis=1)
                concatenated_features[dt].append(sample_seq.astype(np.float32))

    return concatenated_features, np.array(label_types, dtype=np.int64), np.array(label_nodes, dtype=np.int64)


def save_outputs(features, y_type, y_node, fault_type_names, node_id_names, target_specs, target_lens, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    for dt in DATA_TYPES:
        np.save(os.path.join(save_dir, f"concat_{dt}_x.npy"), np.array(features[dt], dtype=np.float32))

    np.save(os.path.join(save_dir, "y_type.npy"), y_type)
    np.save(os.path.join(save_dir, "y_node.npy"), y_node)

    with open(os.path.join(save_dir, "label_names.pkl"), "wb") as f:
        pickle.dump(
            {
                "fault_types": fault_type_names,
                "node_names": ["None"] + node_id_names,
                "sequence_meta": {
                    dt: {
                        "target_len": target_lens[dt],
                        "feature_names": target_specs[dt],
                        "per_node_feature_dim": len(target_specs[dt]),
                        "node_count": len(node_id_names),
                        "input_dim": len(target_specs[dt]) * len(node_id_names),
                    }
                    for dt in DATA_TYPES
                },
            },
            f,
        )


def main():
    args = parse_args()
    base_dataset_dir = dataset_root(args.dataset)
    input_file = args.input_pkl or base_dataset_dir / DEFAULT_INPUT_FILE_NAME
    save_dir = args.save_dir or base_dataset_dir / "preprocess_data" / "TS"
    input_file = input_file.resolve()

    with open(input_file, "rb") as f:
        raw_data = pickle.load(f)

    samples = raw_data["data"]
    target_specs, target_lens, fault_type_names, node_id_names = scan_specs(samples)
    features, y_type, y_node = build_sequences(samples, target_specs, target_lens, node_id_names)
    save_outputs(features, y_type, y_node, fault_type_names, node_id_names, target_specs, target_lens, save_dir)

    print(f"Concatenation preprocess finished. input={input_file}")
    print(f"output={save_dir}")
    for dt in DATA_TYPES:
        print(
            dt,
            np.array(features[dt]).shape,
            "target_len=",
            target_lens[dt],
            "input_dim=",
            len(target_specs[dt]) * len(node_id_names),
        )


if __name__ == "__main__":
    main()
