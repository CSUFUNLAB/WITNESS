import argparse
import pickle
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

if not __package__:
    import sys

    sys.path.insert(0, str(SCRIPT_DIR.parent))

from witness_data import DATA, OUTPUTS, SCENARIOS, resolve_fault_type, row_positions, split_labels

try:
    from sklearn.model_selection import train_test_split as sklearn_train_test_split
except ModuleNotFoundError:
    sklearn_train_test_split = None


DEFAULT_DATASET = "h2h"
DEFAULT_INPUT_FILE_NAME = "network_data_anonymized.pkl"
DEFAULT_PREPROCESS_SUBDIR = "ML"
MODALITY_ORDER = ("iperf", "tcpdump", "warning")
SPLIT_TASKS = ("fault_diagnosis", "fault_classification", "fault_localization")
TIME_COLUMNS = {"timesecs"}
WARNING_ROWS = [
    [0],
    [1],
    [2],
    [3, 0, 0],
    [4, 0, 0],
    [5],
    [6, 0, 0],
    [7, 0, 0],
    [8, 0, 0],
    [9],
    [10],
    [11],
    [12],
    [13],
]
TIME_COLUMN_CANDIDATES = ["timesecs", "timestamp", "time", "seconds"]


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
        "tot_fwd_pkts": "Tot Fwd Pkts",
        "tot_bwd_pkts": "Tot Bwd Pkts",
        "totlen_fwd_pkts": "TotLen Fwd Pkts",
        "totlen_bwd_pkts": "TotLen Bwd Pkts",
        "fwd_pkt_len_max": "Fwd Pkt Len Max",
        "fwd_pkt_len_min": "Fwd Pkt Len Min",
        "fwd_pkt_len_mean": "Fwd Pkt Len Mean",
        "fwd_pkt_len_std": "Fwd Pkt Len Std",
        "bwd_pkt_len_max": "Bwd Pkt Len Max",
        "bwd_pkt_len_min": "Bwd Pkt Len Min",
        "bwd_pkt_len_mean": "Bwd Pkt Len Mean",
        "bwd_pkt_len_std": "Bwd Pkt Len Std",
        "flow_byts_per_s": "Flow Byts/s",
        "flow_pkts_per_s": "Flow Pkts/s",
        "flow_iat_mean": "Flow IAT Mean",
        "flow_iat_std": "Flow IAT Std",
        "flow_iat_max": "Flow IAT Max",
        "flow_iat_min": "Flow IAT Min",
        "fwd_iat_tot": "Fwd IAT Tot",
        "fwd_iat_mean": "Fwd IAT Mean",
        "fwd_iat_std": "Fwd IAT Std",
        "fwd_iat_max": "Fwd IAT Max",
        "fwd_iat_min": "Fwd IAT Min",
        "bwd_iat_tot": "Bwd IAT Tot",
        "bwd_iat_mean": "Bwd IAT Mean",
        "bwd_iat_std": "Bwd IAT Std",
        "bwd_iat_max": "Bwd IAT Max",
        "bwd_iat_min": "Bwd IAT Min",
        "fwd_psh_flags": "Fwd PSH Flags",
        "bwd_psh_flags": "Bwd PSH Flags",
        "fwd_urg_flags": "Fwd URG Flags",
        "bwd_urg_flags": "Bwd URG Flags",
        "fwd_header_len": "Fwd Header Len",
        "bwd_header_len": "Bwd Header Len",
        "fwd_pkts_per_s": "Fwd Pkts/s",
        "bwd_pkts_per_s": "Bwd Pkts/s",
        "pkt_len_min": "Pkt Len Min",
        "pkt_len_max": "Pkt Len Max",
        "pkt_len_mean": "Pkt Len Mean",
        "pkt_len_std": "Pkt Len Std",
        "pkt_len_var": "Pkt Len Var",
        "fin_flag_cnt": "FIN Flag Cnt",
        "syn_flag_cnt": "SYN Flag Cnt",
        "rst_flag_cnt": "RST Flag Cnt",
        "psh_flag_cnt": "PSH Flag Cnt",
        "ack_flag_cnt": "ACK Flag Cnt",
        "urg_flag_cnt": "URG Flag Cnt",
        "cwe_flag_count": "CWE Flag Count",
        "ece_flag_cnt": "ECE Flag Cnt",
        "down_up_ratio": "Down/Up Ratio",
        "pkt_size_avg": "Pkt Size Avg",
        "fwd_seg_size_avg": "Fwd Seg Size Avg",
        "bwd_seg_size_avg": "Bwd Seg Size Avg",
        "fwd_byts_per_b_avg": "Fwd Byts/b Avg",
        "fwd_pkts_per_b_avg": "Fwd Pkts/b Avg",
        "fwd_blk_rate_avg": "Fwd Blk Rate Avg",
        "bwd_byts_per_b_avg": "Bwd Byts/b Avg",
        "bwd_pkts_per_b_avg": "Bwd Pkts/b Avg",
        "bwd_blk_rate_avg": "Bwd Blk Rate Avg",
        "subflow_fwd_pkts": "Subflow Fwd Pkts",
        "subflow_fwd_byts": "Subflow Fwd Byts",
        "subflow_bwd_pkts": "Subflow Bwd Pkts",
        "subflow_bwd_byts": "Subflow Bwd Byts",
        "init_fwd_win_byts": "Init Fwd Win Byts",
        "init_bwd_win_byts": "Init Bwd Win Byts",
        "fwd_act_data_pkts": "Fwd Act Data Pkts",
        "fwd_seg_size_min": "Fwd Seg Size Min",
        "active_mean": "Active Mean",
        "active_std": "Active Std",
        "active_max": "Active Max",
        "active_min": "Active Min",
        "idle_mean": "Idle Mean",
        "idle_std": "Idle Std",
        "idle_max": "Idle Max",
        "idle_min": "Idle Min",
    }

    def selected_feature_names(self):
        selected = []
        for item in fields(self):
            if getattr(self, item.name):
                selected.append(self.NAME_MAP[item.name])
        return selected


def dataset_root(dataset_name):
    return DATA / dataset_name


def extract_original_fault_nodes(node_data):
    if "fault_nodes_original" in node_data:
        return list(node_data["fault_nodes_original"])

    fault_label = node_data.get("fault_label")
    if isinstance(fault_label, pd.DataFrame):
        active_nodes = []
        for col in fault_label.columns:
            if int(fault_label[col].sum()) > 0:
                active_nodes.append(col)
        return active_nodes
    return []


def extract_fault_type_name(node_data):
    fault_label = node_data.get("fault_label")
    if not isinstance(fault_label, pd.DataFrame):
        return "Normal"

    active_types = []
    for fault_type in fault_label.index:
        if str(fault_type).lower() == "normal":
            continue
        if np.nansum(fault_label.loc[fault_type].to_numpy(dtype=float)) > 0:
            active_types.append(str(fault_type))
    if not active_types:
        return "Normal"
    return sorted(active_types)[0]


def infer_anon_node_ids(data_dict):
    for fault_node_dict in data_dict.get("data", {}).values():
        for node_data in fault_node_dict.values():
            fault_label = node_data.get("fault_label")
            if isinstance(fault_label, pd.DataFrame):
                return [int(col) for col in fault_label.columns]

            node_dict = node_data.get("data", {})
            if node_dict:
                return sorted(int(node_id) for node_id in node_dict.keys())

    return []


def align_numeric_frames(dataframes, feature_names):
    if not dataframes:
        return []

    normalized = []
    for df in dataframes.values():
        aligned = df.reindex(columns=feature_names, fill_value=0)
        aligned = aligned.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        normalized.append(aligned)
    return normalized


def build_mean_vec(dataframes, feature_names):
    normalized = align_numeric_frames(dataframes, feature_names)
    if not normalized:
        return np.zeros(len(feature_names), dtype=np.float32)

    df_all = pd.concat(normalized, ignore_index=True)
    mean_vec = df_all.mean(axis=0).to_numpy(dtype=np.float32)
    return np.nan_to_num(mean_vec, nan=0.0, posinf=0.0, neginf=0.0)


def transform_iperf_vec(mean_vec, feature_names):
    vec = mean_vec.copy()
    for idx, col in enumerate(feature_names):
        if col in TIME_COLUMNS:
            vec[idx] = vec[idx] % 300.0
    return vec


def fit_scale(node_vectors, feature_names=None, force_time_scale=False):
    if not node_vectors:
        return np.ones(0, dtype=np.float32)

    stacked = np.stack(node_vectors)
    scale = np.max(np.abs(stacked), axis=0)
    scale[scale == 0] = 1.0

    if force_time_scale and feature_names is not None:
        for idx, col in enumerate(feature_names):
            if col in TIME_COLUMNS:
                scale[idx] = 300.0

    return scale.astype(np.float32)


def get_warning_feature_names():
    names = ["event_count", "time_mean"]
    for code, row in enumerate(WARNING_ROWS):
        for level_idx in range(len(row)):
            names.append(f"WarnCode{code}_Level{level_idx + 1}")
    return names


def pick_time_column(columns):
    lowered = {col.lower(): col for col in columns}
    for candidate in TIME_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]
    return None


def build_warning_vec(dataframes):
    feature_names = get_warning_feature_names()
    if not dataframes:
        return np.zeros(len(feature_names), dtype=np.float32)

    frames = []
    for df in dataframes.values():
        if df is None or df.empty:
            continue
        frames.append(df.copy())

    if not frames:
        return np.zeros(len(feature_names), dtype=np.float32)

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.replace([np.inf, -np.inf], np.nan)

    event_count = float(len(df_all))
    time_mean = 0.0
    time_col = pick_time_column(df_all.columns)
    if time_col is not None:
        time_series = pd.to_numeric(df_all[time_col], errors="coerce").fillna(0.0)
        time_mean = float(time_series.mean() % 300.0)

    hot_matrix = np.zeros(sum(len(row) for row in WARNING_ROWS), dtype=np.float32)
    if "code" in df_all.columns and "level" in df_all.columns:
        code_series = pd.to_numeric(df_all["code"], errors="coerce")
        level_series = pd.to_numeric(df_all["level"], errors="coerce")
        offset = 0
        for code, row in enumerate(WARNING_ROWS):
            width = len(row)
            code_mask = code_series == code
            for level_idx in range(width):
                target_level = level_idx + 1
                hot_matrix[offset + level_idx] = float((code_mask & (level_series == target_level)).sum())
            offset += width

    return np.concatenate(([event_count, time_mean], hot_matrix)).astype(np.float32)


def init_dataset_state(feature_names):
    return {
        "feature_names": feature_names,
        "raw_samples": [],
    }


def build_raw_states(data_dict, node_ids):
    iperf_features = list(data_dict["feature"]["iperf"])
    tcpdump_selector = TcpdumpMetricSelector()
    tcpdump_features = tcpdump_selector.selected_feature_names()
    warning_features = get_warning_feature_names()

    states = {
        "iperf": init_dataset_state(iperf_features),
        "tcpdump": init_dataset_state(tcpdump_features),
        "warning": init_dataset_state(warning_features),
    }

    for total_fault_type, fault_node_dict in data_dict["data"].items():
        for fault_index, node_data in fault_node_dict.items():
            node_dict = node_data["data"]
            common_meta = {
                "fault_label": node_data["fault_label"],
                "fault_index": fault_index,
                "sample_name": f"data_{total_fault_type}_index_{fault_index}",
                "fault_node_ordinal": node_data.get("fault_node_ordinal"),
                "original_fault_nodes": extract_original_fault_nodes(node_data),
                "fault_type": extract_fault_type_name(node_data),
            }
            common_meta["fault_type"] = resolve_fault_type(
                common_meta["sample_name"], common_meta["fault_type"], common_meta["fault_node_ordinal"],
            )
            if "node_mapping" in node_data:
                mapping = node_data["node_mapping"]
                common_meta["real_node_mask"] = [
                    mapping.get(node_id, mapping.get(str(node_id))) is not None for node_id in node_ids
                ]

            iperf_vectors = []
            tcpdump_vectors = []
            warning_vectors = []

            for node_id in node_ids:
                datatypes = node_dict.get(node_id, {})

                iperf_vec = transform_iperf_vec(
                    build_mean_vec(datatypes.get("iperf", {}), iperf_features),
                    iperf_features,
                )
                tcpdump_vec = build_mean_vec(datatypes.get("tcpdump", {}), tcpdump_features)
                warning_vec = build_warning_vec(datatypes.get("warning", {}))

                iperf_vectors.append(iperf_vec)
                tcpdump_vectors.append(tcpdump_vec)
                warning_vectors.append(warning_vec)

            states["iperf"]["raw_samples"].append((iperf_vectors, common_meta))
            states["tcpdump"]["raw_samples"].append((tcpdump_vectors, common_meta))
            states["warning"]["raw_samples"].append((warning_vectors, common_meta))

    return states


def finalize_dataset(raw_samples, scale):
    data_list = []
    fault_node_list = []
    original_fault_nodes_list = []
    fault_type_list = []
    sample_name_list = []

    for sample_vectors, meta in raw_samples:
        normalized = [
            np.nan_to_num(vec / scale, nan=0.0, posinf=0.0, neginf=0.0)
            for vec in sample_vectors
        ]
        data_list.append(np.concatenate(normalized).astype(np.float32))
        fault_node_list.append(meta["fault_node_ordinal"])
        original_fault_nodes_list.append(meta["original_fault_nodes"])
        fault_type_list.append(meta["fault_type"])
        sample_name_list.append(meta["sample_name"])

    return data_list, fault_node_list, original_fault_nodes_list, fault_type_list, sample_name_list


def validate_selected_features(selected_features, available_features):
    missing = [feature for feature in selected_features if feature not in available_features]
    if missing:
        raise ValueError(f"Selected features are missing from input pickle: {missing}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=SCENARIOS,
        default=DEFAULT_DATASET,
        help="Dataset directory name under dataset/. Example: iot or h2h.",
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
        "--modalities",
        nargs="+",
        choices=list(MODALITY_ORDER),
        default=list(MODALITY_ORDER),
        help="Modalities to process. Example: --modalities warning",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for preprocessed train/test pickle files. Defaults to "
            "methods/outputs/preprocessing/<dataset>/ML."
        ),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        help="Reuse the sample IDs and ordering in an existing ML/train and ML/test split.",
    )
    parser.add_argument(
        "--split-task",
        choices=SPLIT_TASKS,
        default="fault_diagnosis",
        help=(
            "Split target matching main.py. fault_diagnosis keeps all samples; "
            "fault_classification and fault_localization keep only fault samples."
        ),
    )
    parser.add_argument("--train-size", type=float, default=0.8)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def task_indices_and_stratify(raw_samples, split_task):
    fault_types = np.array([meta["fault_type"] for _, meta in raw_samples])
    fault_nodes = np.array([meta["fault_node_ordinal"] for _, meta in raw_samples], dtype=int)
    all_indices = np.arange(len(raw_samples))

    if split_task == "fault_diagnosis":
        indices = all_indices
        stratify = np.where(fault_types == "Normal", 0, 1)
    elif split_task == "fault_classification":
        mask = fault_types != "Normal"
        indices = all_indices[mask]
        stratify = fault_types[mask]
    elif split_task == "fault_localization":
        mask = fault_nodes != 0
        indices = all_indices[mask]
        stratify = fault_nodes[mask]
    else:
        raise ValueError(f"Unknown split task: {split_task}")

    if len(indices) == 0:
        raise ValueError(f"No samples are available for split task: {split_task}")

    return indices, stratify


def split_indices(raw_samples, args):
    indices, stratify = task_indices_and_stratify(raw_samples, args.split_task)

    if sklearn_train_test_split is None:
        return fallback_train_test_split(
            indices,
            args.train_size,
            args.test_size,
            args.random_state,
            stratify,
        )

    try:
        train_indices, test_indices = sklearn_train_test_split(
            indices,
            train_size=args.train_size,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=stratify,
        )
    except ValueError:
        train_indices, test_indices = sklearn_train_test_split(
            indices,
            train_size=args.train_size,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=None,
        )

    return list(train_indices), list(test_indices)


def split_sizes(sample_count, train_size, test_size):
    if isinstance(test_size, float):
        n_test = int(np.ceil(test_size * sample_count))
    else:
        n_test = int(test_size)

    if isinstance(train_size, float):
        n_train = int(np.floor(train_size * sample_count))
    else:
        n_train = int(train_size)

    if n_train + n_test > sample_count:
        raise ValueError(
            f"train_size + test_size is larger than sample count: {n_train} + {n_test} > {sample_count}"
        )
    return n_train, n_test


def fallback_train_test_split(indices, train_size, test_size, random_state, stratify):
    rng = np.random.RandomState(random_state)
    indices = np.asarray(indices)
    n_train, n_test = split_sizes(len(indices), train_size, test_size)

    if stratify is None:
        shuffled = rng.permutation(indices)
        return list(shuffled[n_test : n_test + n_train]), list(shuffled[:n_test])

    stratify = np.asarray(stratify)
    unique_labels, class_counts = np.unique(stratify, return_counts=True)
    if np.any(class_counts < 2):
        return fallback_train_test_split(indices, train_size, test_size, random_state, None)

    train_parts = []
    test_parts = []
    for label in unique_labels:
        class_indices = indices[stratify == label]
        shuffled = rng.permutation(class_indices)
        class_test_count = max(1, int(round(len(class_indices) * n_test / len(indices))))
        class_train_count = max(1, int(round(len(class_indices) * n_train / len(indices))))
        class_train_count = min(class_train_count, len(shuffled) - class_test_count)
        test_parts.extend(shuffled[:class_test_count])
        train_parts.extend(shuffled[class_test_count : class_test_count + class_train_count])

    train_parts = list(rng.permutation(train_parts))[:n_train]
    test_parts = list(rng.permutation(test_parts))[:n_test]
    return train_parts, test_parts


def subset_list(values, indices):
    return [values[i] for i in indices]


def subset_payload(payload, indices):
    split_payload = {
        key: subset_list(value, indices)
        for key, value in payload.items()
        if key not in {"feature_names", "split"}
    }
    split_payload["feature_names"] = payload["feature_names"]
    return split_payload


def output_path(output_dir, modality, split_name):
    return output_dir / split_name / f"{modality}_dataset.pkl"


def validate_modalities(data_dict, selected_modalities):
    if "tcpdump" not in selected_modalities:
        return

    tcpdump_selector = TcpdumpMetricSelector()
    selected_features = tcpdump_selector.selected_feature_names()
    available_features = list(data_dict["feature"]["tcpdump"])
    if not selected_features:
        raise ValueError("No tcpdump feature is enabled. Set at least one metric to True.")
    validate_selected_features(selected_features, available_features)


def build_full_payload(state, scale):
    data, fault_node, original_fault_nodes, fault_type, sample_name = finalize_dataset(
        state["raw_samples"],
        scale,
    )
    payload = {
        "data": data,
        "faut_type": fault_type,
        "faut_node": fault_node,
        "feature_names": state["feature_names"],
        "original_fault_nodes": original_fault_nodes,
        "sample_name": sample_name,
    }
    if all("real_node_mask" in meta for _, meta in state["raw_samples"]):
        payload["real_node_mask"] = [meta["real_node_mask"] for _, meta in state["raw_samples"]]
    return payload


def modality_scale(modality, state, train_indices):
    training_nodes = [vec for i in train_indices for vec in state["raw_samples"][i][0]]
    if modality == "iperf":
        return fit_scale(
            training_nodes,
            state["feature_names"],
            force_time_scale=True,
        )

    scale = fit_scale(training_nodes)
    if modality == "warning" and scale.size > 1:
        scale[1] = 300.0
    return scale


def save_payload(output_path, payload):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    args = parse_args()
    base_dataset_dir = dataset_root(args.dataset)
    input_pkl = args.input_pkl or base_dataset_dir / DEFAULT_INPUT_FILE_NAME
    output_dir = args.output_dir or OUTPUTS / "preprocessing" / args.dataset / DEFAULT_PREPROCESS_SUBDIR
    input_pkl = input_pkl.resolve()
    selected_modalities = set(args.modalities)

    for modality in selected_modalities:
        for part in ("train", "test"):
            path = output_path(output_dir, modality, part)
            if path.exists():
                raise FileExistsError(f"{path} already exists. Choose a fresh --output-dir.")

    with open(input_pkl, "rb") as f:
        data_dict = pickle.load(f)

    validate_modalities(data_dict, selected_modalities)

    node_ids = infer_anon_node_ids(data_dict)
    if not node_ids:
        raise ValueError(f"Failed to infer anonymized node ids from input pickle: {input_pkl}")
    print(f"using anonymized node ids: {node_ids}")

    states = build_raw_states(data_dict, node_ids)
    reference_modality = next(modality for modality in MODALITY_ORDER if modality in selected_modalities)
    samples = states[reference_modality]["raw_samples"]
    if args.split_dir:
        fixed = split_labels(args.split_dir)
        known = {meta["sample_name"] for _, meta in samples}
        required = set(fixed["train"][0]) | set(fixed["test"][0])
        if known != required:
            raise ValueError("The input pickle and the fixed split contain different sample IDs.")
        names = [meta["sample_name"] for _, meta in samples]
        train_indices, test_indices = (row_positions(names, fixed[part][0]) for part in ("train", "test"))
        for part, indices in (("train", train_indices), ("test", test_indices)):
            _, types, nodes = fixed[part]
            actual = [(samples[i][1]["fault_type"], samples[i][1]["fault_node_ordinal"]) for i in indices]
            if actual != list(zip(types, nodes)):
                raise ValueError(f"{part} labels in the input pickle disagree with the fixed split.")
    else:
        train_indices, test_indices = split_indices(samples, args)

    print(f"split task: {args.split_task}")
    print(f"train samples: {len(train_indices)}")
    print(f"test samples: {len(test_indices)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for modality in MODALITY_ORDER:
        if modality not in selected_modalities:
            continue

        scale = modality_scale(modality, states[modality], train_indices)
        full_payload = build_full_payload(states[modality], scale)

        train_payload = subset_payload(full_payload, train_indices)
        test_payload = subset_payload(full_payload, test_indices)

        train_path = output_path(output_dir, modality, "train")
        test_path = output_path(output_dir, modality, "test")
        save_payload(train_path, train_payload)
        save_payload(test_path, test_payload)

        print(f"saved {train_path}")
        print(f"saved {test_path}")


if __name__ == "__main__":
    main()
