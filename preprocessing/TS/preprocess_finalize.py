import argparse
import os
import pickle
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET = "h2h"
DATA_TYPES = ["iperf", "tcpdump", "warning"]
CLIP_VALUE = 1e6


def dataset_root(dataset_name):
    return DATASET_ROOT / dataset_name


@dataclass
class TcpdumpMetricSelector:
    src_port: bool = True
    dst_port: bool = True
    protocol: bool = True
    flow_duration: bool = True
    fwd_pkt_len_mean: bool = True
    bwd_pkt_len_mean: bool = True
    flow_byts_per_s: bool = True
    flow_pkts_per_s: bool = True
    flow_iat_mean: bool = True
    fwd_iat_mean: bool = True
    bwd_iat_mean: bool = True
    fwd_pkts_per_s: bool = True
    bwd_pkts_per_s: bool = True
    pkt_len_mean: bool = True
    pkt_size_avg: bool = True
    fwd_seg_size_avg: bool = True
    bwd_seg_size_avg: bool = True
    fwd_byts_per_b_avg: bool = True
    fwd_pkts_per_b_avg: bool = True
    fwd_blk_rate_avg: bool = True
    bwd_byts_per_b_avg: bool = True
    bwd_pkts_per_b_avg: bool = True
    bwd_blk_rate_avg: bool = True
    active_mean: bool = True
    idle_mean: bool = True

    NAME_MAP = {
        "src_port": "Src Port",
        "dst_port": "Dst Port",
        "protocol": "Protocol",
        "flow_duration": "Flow Duration",
        "fwd_pkt_len_mean": "Fwd Pkt Len Mean",
        "bwd_pkt_len_mean": "Bwd Pkt Len Mean",
        "flow_byts_per_s": "Flow Byts/s",
        "flow_pkts_per_s": "Flow Pkts/s",
        "flow_iat_mean": "Flow IAT Mean",
        "fwd_iat_mean": "Fwd IAT Mean",
        "bwd_iat_mean": "Bwd IAT Mean",
        "fwd_pkts_per_s": "Fwd Pkts/s",
        "bwd_pkts_per_s": "Bwd Pkts/s",
        "pkt_len_mean": "Pkt Len Mean",
        "pkt_size_avg": "Pkt Size Avg",
        "fwd_seg_size_avg": "Fwd Seg Size Avg",
        "bwd_seg_size_avg": "Bwd Seg Size Avg",
        "fwd_byts_per_b_avg": "Fwd Byts/b Avg",
        "fwd_pkts_per_b_avg": "Fwd Pkts/b Avg",
        "fwd_blk_rate_avg": "Fwd Blk Rate Avg",
        "bwd_byts_per_b_avg": "Bwd Byts/b Avg",
        "bwd_pkts_per_b_avg": "Bwd Pkts/b Avg",
        "bwd_blk_rate_avg": "Bwd Blk Rate Avg",
        "active_mean": "Active Mean",
        "idle_mean": "Idle Mean",
    }

    def selected_feature_names(self):
        return [self.NAME_MAP[item.name] for item in fields(self) if getattr(self, item.name)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Dataset directory name under dataset/. Example: h2h or iot.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing concat numpy files and label_names.pkl. "
            "Defaults to dataset/<dataset>/preprocess_data/TS."
        ),
    )
    parser.add_argument(
        "--keep-all-tcpdump-metrics",
        action="store_true",
        help="Do not filter tcpdump dimensions during finalization.",
    )
    return parser.parse_args()


def clean_array(X):
    X = np.nan_to_num(X, nan=0.0, posinf=CLIP_VALUE, neginf=-CLIP_VALUE)
    X = np.clip(X, -CLIP_VALUE, CLIP_VALUE)
    return X.astype(np.float32)


def normalize_array(X):
    feat_min = X.min(axis=(0, 1))
    feat_max = X.max(axis=(0, 1))
    denom = feat_max - feat_min
    denom[denom == 0] = 1.0
    X_norm = (X - feat_min) / denom
    return X_norm.astype(np.float32), feat_min.astype(np.float32), feat_max.astype(np.float32)


def load_label_names(save_dir):
    label_path = os.path.join(save_dir, "label_names.pkl")
    if not os.path.exists(label_path):
        return {}

    with open(label_path, "rb") as f:
        return pickle.load(f)


def save_label_names(save_dir, label_names):
    with open(os.path.join(save_dir, "label_names.pkl"), "wb") as f:
        pickle.dump(label_names, f)


def select_tcpdump_metrics(X, label_names):
    sequence_meta = label_names.get("sequence_meta", {})
    tcpdump_meta = sequence_meta.get("tcpdump", {})
    feature_names = tcpdump_meta.get("feature_names")
    node_count = int(tcpdump_meta.get("node_count", 0))

    if not feature_names or node_count <= 0:
        raise ValueError(
            "Missing tcpdump feature metadata in label_names.pkl. "
            "Please rerun preprocess_concat.py before preprocess_finalize.py."
        )

    selector = TcpdumpMetricSelector()
    selected_features = selector.selected_feature_names()
    missing = [name for name in selected_features if name not in feature_names]
    if missing:
        raise ValueError(f"Selected tcpdump features are missing from concat data: {missing}")

    per_node_dim = len(feature_names)
    expected_dim = per_node_dim * node_count
    if X.shape[2] != expected_dim:
        raise ValueError(
            f"tcpdump input_dim mismatch: got {X.shape[2]}, "
            f"expected {expected_dim} ({per_node_dim} features * {node_count} nodes)."
        )

    selected_per_node = [feature_names.index(name) for name in selected_features]
    selected_columns = []
    for node_idx in range(node_count):
        offset = node_idx * per_node_dim
        selected_columns.extend(offset + idx for idx in selected_per_node)

    tcpdump_meta["full_feature_names"] = feature_names
    tcpdump_meta["feature_names"] = selected_features
    tcpdump_meta["selected_feature_names"] = selected_features
    tcpdump_meta["selected_feature_indices"] = selected_per_node
    tcpdump_meta["per_node_feature_dim"] = len(selected_features)
    tcpdump_meta["input_dim"] = len(selected_features) * node_count
    sequence_meta["tcpdump"] = tcpdump_meta
    label_names["sequence_meta"] = sequence_meta

    return X[:, :, selected_columns], selected_features


def main():
    args = parse_args()
    base_dataset_dir = dataset_root(args.dataset)
    save_dir = args.save_dir or base_dataset_dir / "preprocess_data" / "TS"
    label_names = load_label_names(save_dir)
    stats = {}

    for dt in DATA_TYPES:
        concat_path = os.path.join(save_dir, f"concat_{dt}_x.npy")
        if not os.path.exists(concat_path):
            print(f"Skip {dt}: missing {concat_path}")
            continue

        X = np.load(concat_path)
        X = clean_array(X)

        if dt == "tcpdump" and not args.keep_all_tcpdump_metrics:
            X, selected_features = select_tcpdump_metrics(X, label_names)
            print(f"tcpdump selected metrics: {selected_features}")

        X_norm, feat_min, feat_max = normalize_array(X)
        np.save(os.path.join(save_dir, f"{dt}_x.npy"), X_norm)

        stats[dt] = {
            "feature_min": feat_min,
            "feature_max": feat_max,
            "shape": X_norm.shape,
        }

        print(f"{dt} normalized shape: {X_norm.shape}")
        print(f"{dt} feature_min:")
        print(feat_min)
        print(f"{dt} feature_max:")
        print(feat_max)

    if label_names:
        save_label_names(save_dir, label_names)

    with open(os.path.join(save_dir, "normalization_stats.pkl"), "wb") as f:
        pickle.dump(stats, f)

    print("Finalize preprocess finished.")


if __name__ == "__main__":
    main()
