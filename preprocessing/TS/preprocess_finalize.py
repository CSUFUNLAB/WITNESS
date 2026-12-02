"""Fit per-column sequence min/max on train rows and transform both partitions."""

import argparse
import pickle
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from witness_data import MODALITIES, OUTPUTS, SCENARIOS, read_pickle

CLIP_VALUE = 1e6
BLOCK_ROWS = 32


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


def columns_for(modality, array, metadata, keep_all_tcpdump):
    names = metadata["feature_names"]
    count = metadata["node_count"]
    if array.shape[2] != len(names) * count:
        raise ValueError(f"{modality}: sequence width does not agree with metadata.")
    if modality != "tcpdump" or keep_all_tcpdump:
        return np.arange(array.shape[2])
    selected = TcpdumpMetricSelector().selected_feature_names()
    missing = set(selected) - set(names)
    if missing:
        raise ValueError(f"Selected trace fields are missing: {sorted(missing)}")
    indices = np.asarray([names.index(name) for name in selected])
    metadata.update(
        full_feature_names=names, feature_names=selected, selected_feature_names=selected,
        selected_feature_indices=indices.tolist(), per_node_feature_dim=len(selected),
        input_dim=len(selected) * count,
    )
    return np.concatenate([indices + node * len(names) for node in range(count)])


def clean_block(block, columns):
    result = np.take(block, columns, axis=2).astype(np.float32, copy=False)
    np.nan_to_num(result, copy=False, nan=0.0, posinf=CLIP_VALUE, neginf=-CLIP_VALUE)
    np.clip(result, -CLIP_VALUE, CLIP_VALUE, out=result)
    return result


def normalize_sequences(source, train_rows, columns, destination):
    low = np.full(len(columns), np.inf, dtype=np.float32)
    high = np.full(len(columns), -np.inf, dtype=np.float32)
    for start in range(0, len(train_rows), BLOCK_ROWS):
        block = clean_block(source[train_rows[start:start + BLOCK_ROWS]], columns)
        np.minimum(low, block.min(axis=(0, 1)), out=low)
        np.maximum(high, block.max(axis=(0, 1)), out=high)
    scale = high - low
    scale[scale == 0] = 1.0
    shape = (*source.shape[:2], len(columns))
    result = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, len(source), BLOCK_ROWS):
        block = clean_block(source[start:start + BLOCK_ROWS], columns)
        result[start:start + len(block)] = (block - low) / scale
    result.flush()
    return {"feature_min": low, "feature_max": high, "shape": shape, "fit_partition": "train"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SCENARIOS, default="h2h")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--keep-all-tcpdump-metrics", action="store_true")
    args = parser.parse_args()
    folder = args.save_dir or OUTPUTS / "preprocessing" / args.dataset / "TS"
    for modality in MODALITIES:
        target = folder / f"{modality}_x.npy"
        if target.exists():
            raise FileExistsError(f"{target} already exists. Use a new preparation directory.")
    metadata_path = folder / "label_names.pkl"
    labels = read_pickle(metadata_path)
    if "sample_names" not in labels or "train_indices" not in labels:
        raise ValueError("This cache has no named training rows. Run preprocessing.TS.preprocess first.")
    n_rows = len(labels["sample_names"])
    train_rows = np.asarray(labels["train_indices"], dtype=np.int64)
    if not len(train_rows) or len(np.unique(train_rows)) != len(train_rows):
        raise ValueError("Training indices must be nonempty and unique.")
    if train_rows.min() < 0 or train_rows.max() >= n_rows:
        raise ValueError("Training indices are outside the sequence array.")
    stats = {}
    for modality in MODALITIES:
        source = np.load(folder / f"concat_{modality}_x.npy", mmap_mode="r", allow_pickle=False)
        if source.ndim != 3 or len(source) != n_rows:
            raise ValueError(f"{modality}: sequence rows do not agree with sample metadata.")
        selected = columns_for(
            modality, source, labels["sequence_meta"][modality], args.keep_all_tcpdump_metrics,
        )
        stats[modality] = normalize_sequences(source, train_rows, selected, folder / f"{modality}_x.npy")
        print(f"{modality}: {stats[modality]['shape']}")
    with metadata_path.open("wb") as stream:
        pickle.dump(labels, stream)
    with (folder / "normalization_stats.pkl").open("wb") as stream:
        pickle.dump(stats, stream)


if __name__ == "__main__":
    main()
