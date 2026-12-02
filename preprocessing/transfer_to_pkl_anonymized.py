import argparse
import hashlib
import json
import os
import pickle
import random
import re
import stat
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from witness_data import OUTPUTS, SCENARIOS

warnings.filterwarnings("ignore")

fault_type_list = [
    "Normal",
    "NodeCrash",
    "PoorLinkQuality",
    "AppCrash",
    "AppSlowdown",
    "TrafficOverload",
    "HiddenNode",
    "RateAdaptation",
    "ProbeFailure",
    "BeaconLoss",
    "BufferBloat",
    "QueueOverflow",
    "LinkFailure",
]

full_label = [
    "file_type",
    "timesecs",
    "protocol",
    "blksize",
    "bits_per_second",
    "bytes",
    "end",
    "omitted",
    "packets",
    "pmtu",
    "retransmits",
    "rtt",
    "rttvar",
    "jitter_ms",
    "lost_packets",
    "lost_percent",
    "seconds",
    "sender",
    "snd_cwnd",
    "socket",
    "start",
]

DEFAULT_WARNING_COLUMNS = ["code", "level"]
ANON_NODE_COUNT = 8
ANON_NODE_IDS = list(range(ANON_NODE_COUNT))
ANON_NODE_ORDINALS = list(range(1, ANON_NODE_COUNT + 1))
BSS_GROUPS = [
    {"ap": 3, "nodes": [3, 5, 11, 12, 18, 19, 20, 26]},
    {"ap": 13, "nodes": [13, 23, 30, 31, 32, 33, 34]},
    {"ap": 22, "nodes": [22, 9, 17, 24, 25, 27]},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Pack an explicitly selected directory of converted WITNESS samples.")
    parser.add_argument("--dataset", choices=SCENARIOS, default="h2h")
    parser.add_argument(
        "--root-dir",
        required=True,
        type=Path,
        help="Extracted directory containing the sample folders and their converted CSV/JSON files.",
    )
    parser.add_argument(
        "--output-pkl",
        type=Path,
        help="Defaults to methods/outputs/preprocessing/<dataset>/network_data_anonymized.pkl.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260416,
        help="Base seed used for deterministic anonymized node shuffling.",
    )
    return parser.parse_args()


def empty_node():
    return {"iperf": {}, "tcpdump": {}, "warning": {}}


def read_csv_auto(file_path, nrows=None):
    try:
        return pd.read_csv(file_path, encoding="utf-8", nrows=nrows)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="gbk", nrows=nrows)


def str_to_num(value):
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, str):
        val = value.strip().lower()
        mapping = {
            "client": 0,
            "server": 1,
            "tcp": 0,
            "udp": 1,
            "false": 0,
            "true": 1,
        }
        return mapping.get(val, np.nan)
    return value


def load_iperf_df(file_path):
    df = read_csv_auto(file_path)
    df = df.apply(lambda col: col.map(str_to_num))
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    missing = [col for col in full_label if col not in df.columns]
    for col in missing:
        df[col] = 0.0

    return df[full_label].astype(np.float32)


def safe_load_json(file_path):
    text = None
    for enc in ["utf-8", "gbk"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise ValueError(f"Cannot decode JSON file: {file_path}")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    objs = []
    decoder = json.JSONDecoder()
    idx = 0
    text = text.strip()

    while idx < len(text):
        try:
            obj, end = decoder.raw_decode(text[idx:])
            objs.append(obj)
            idx += end
            while idx < len(text) and text[idx].isspace():
                idx += 1
        except json.JSONDecodeError:
            break

    if objs:
        return objs

    parsed_lines = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                parsed_lines.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return parsed_lines if parsed_lines else None


def build_warning_df(file_path):
    warning_data = safe_load_json(file_path)
    if isinstance(warning_data, list) and warning_data:
        df_warning = pd.DataFrame(warning_data)
    elif isinstance(warning_data, dict):
        df_warning = pd.DataFrame([warning_data])
    else:
        df_warning = pd.DataFrame(columns=DEFAULT_WARNING_COLUMNS)

    if df_warning.empty:
        for col in DEFAULT_WARNING_COLUMNS:
            if col not in df_warning.columns:
                df_warning[col] = []
        return df_warning

    for col in DEFAULT_WARNING_COLUMNS:
        if col not in df_warning.columns:
            df_warning[col] = 0

    return df_warning


def build_tcpdump_df(file_path):
    df = read_csv_auto(file_path)
    df = df.drop(columns=[col for col in df if str(col).strip().lower() == "label"])
    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.dropna(axis=1, how="all").fillna(0.0)
    return numeric_df.astype(np.float32)


def merge_feature_columns(existing, new_columns):
    merged = list(existing)
    for col in new_columns:
        if col not in merged:
            merged.append(col)
    return merged


def make_zero_frame(columns):
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(
        [np.zeros(len(columns), dtype=np.float32)],
        columns=columns,
    )


def make_empty_frame(columns):
    return pd.DataFrame(columns=columns)


def normalize_numeric_df(df, columns):
    if not columns:
        return pd.DataFrame()
    if df is None or df.empty:
        return make_zero_frame(columns)

    aligned = df.reindex(columns=columns, fill_value=0)
    aligned = aligned.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return aligned.astype(np.float32)


def is_link(path):
    info = os.lstat(path)
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def build_raw_data_dict(root_dir):
    if not root_dir.is_dir() or is_link(root_dir):
        raise ValueError("Select an extracted raw sample directory, rather than an archive or directory link.")
    data_dict = {
        "feature": {
            "iperf": full_label.copy(),
            "tcpdump": [],
            "warning": [],
        },
        "data": {},
    }

    count = 0
    for root, dirs, files in os.walk(root_dir):
        if Path(root) == root_dir:
            dirs[:] = [d for d in dirs if re.search(r"data_fault_.+_index_\d+$", d)]
        elif Path(root).parent == root_dir:
            dirs[:] = [d for d in dirs if re.fullmatch(r"node_\d+", d)]
        dirs[:] = [d for d in dirs if not is_link(Path(root) / d)]
        dirs.sort()
        files.sort()
        for filename in files:
            count += 1
            if count % 1000 == 0:
                print(f"processed {count} files")

            if not (filename.endswith(".csv") or filename.endswith(".json")):
                continue

            file_path = os.path.join(root, filename)
            if is_link(file_path):
                continue
            rel_path = os.path.relpath(file_path, root_dir)
            parts = rel_path.split(os.sep)
            if len(parts) < 3:
                continue

            meta = parts[0]
            matches = re.findall(r"fault_([a-zA-Z0-9]+)_node((?:_\d+)+)", meta)
            if not matches:
                continue

            index_match = re.search(r"index_(\d+)", meta)
            total_match = re.search(r"data_(.*)_index_\d+", meta)
            node_match = re.search(r"node_(\d+)", parts[1])
            if index_match is None or total_match is None or node_match is None:
                continue

            fault_dict = {
                fault: list(map(int, nodes.strip("_").split("_")))
                for fault, nodes in matches
            }
            fault_index = int(index_match.group(1))
            total_fault_type = total_match.group(1)
            node_id = int(node_match.group(1))

            sample = data_dict["data"].setdefault(total_fault_type, {}).setdefault(
                fault_index,
                {
                    "data": {},
                    "fault_dict": fault_dict,
                    "fault_nodes": sorted(
                        {
                            node
                            for fault_type, nodes in fault_dict.items()
                            if fault_type != "Normal"
                            for node in nodes
                        }
                    ),
                },
            )
            sample["fault_dict"] = fault_dict
            sample["fault_nodes"] = sorted(
                {
                    node
                    for fault_type, nodes in fault_dict.items()
                    if fault_type != "Normal"
                    for node in nodes
                }
            )

            node_data = sample["data"].setdefault(node_id, empty_node())

            if filename.endswith(".csv") and "pcap_Flow" not in filename:
                node_data["iperf"][len(node_data["iperf"])] = load_iperf_df(file_path)
            elif "pcap_Flow" in filename and filename.endswith(".csv"):
                df = build_tcpdump_df(file_path)
                data_dict["feature"]["tcpdump"] = merge_feature_columns(
                    data_dict["feature"]["tcpdump"],
                    list(df.columns),
                )
                node_data["tcpdump"][len(node_data["tcpdump"])] = df
            elif filename.endswith("warning.json"):
                df = build_warning_df(file_path)
                data_dict["feature"]["warning"] = merge_feature_columns(
                    data_dict["feature"]["warning"],
                    list(df.columns),
                )
                node_data["warning"][len(node_data["warning"])] = df

    if not data_dict["feature"]["warning"]:
        data_dict["feature"]["warning"] = DEFAULT_WARNING_COLUMNS.copy()

    if not data_dict["data"]:
        raise ValueError(f"No converted WITNESS samples were found in {root_dir}.")
    return data_dict


def build_fault_label(fault_dict, anonymized_positions, is_adhoc):
    fault_label = pd.DataFrame(
        0,
        index=fault_type_list if is_adhoc else fault_type_list[:-1],
        columns=ANON_NODE_IDS,
        dtype=int,
    )
    for fault_type, nodes in fault_dict.items():
        if fault_type == "Normal":
            continue
        if fault_type not in fault_label.index:
            raise ValueError(f"Unexpected fault type for this scenario: {fault_type}")
        for node in nodes:
            anon_idx = anonymized_positions.get(node)
            if anon_idx is not None:
                fault_label.loc[fault_type, anon_idx] = 1
    return fault_label


def build_fault_node_ordinal(sample, anonymized_positions):
    fault_nodes = sample.get("fault_nodes", [])
    if not fault_nodes:
        return 0

    for node in fault_nodes:
        anon_idx = anonymized_positions.get(node)
        if anon_idx is not None:
            return anon_idx + 1
    return 0


def get_group_for_node(node_id):
    for group in BSS_GROUPS:
        if node_id in group["nodes"]:
            return group
    return None


def choose_group(sample, total_fault_type, fault_index):
    fault_nodes = sample.get("fault_nodes", [])
    for node in fault_nodes:
        group = get_group_for_node(node)
        if group is not None:
            return group

    available_nodes = set(sample.get("data", {}).keys())
    candidate_groups = [
        group for group in BSS_GROUPS if available_nodes.intersection(group["nodes"])
    ]
    if candidate_groups:
        ordered = sorted(candidate_groups, key=lambda item: item["ap"])
        selector = stable_seed(f"{total_fault_type}:{fault_index}:group", 0)
        return ordered[selector % len(ordered)]

    return BSS_GROUPS[0]


def stable_seed(token, base_seed):
    digest = hashlib.sha256(f"{base_seed}:{token}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def anonymize_sample(sample, total_fault_type, fault_index, feature_dict, base_seed, is_adhoc):
    raw_nodes = sample.get("data", {})
    if is_adhoc:
        selected_nodes = sorted(raw_nodes)
        if len(selected_nodes) > ANON_NODE_COUNT:
            raise ValueError(f"Ad hoc sample {total_fault_type}/{fault_index} has more than eight nodes.")
        selected_ap = None
    else:
        selected_group = choose_group(sample, total_fault_type, fault_index)
        selected_nodes = list(selected_group["nodes"])[:ANON_NODE_COUNT]
        selected_ap = selected_group["ap"]

    token = f"{total_fault_type}:{fault_index}"
    rng = random.Random(stable_seed(token, base_seed))
    shuffled_nodes = selected_nodes.copy()
    rng.shuffle(shuffled_nodes)

    anonymized_positions = {
        node_id: anon_idx for anon_idx, node_id in enumerate(shuffled_nodes)
    }
    anonymized_data = {}

    for anon_idx, original_node in enumerate(shuffled_nodes):
        raw_entry = raw_nodes.get(original_node, empty_node())
        anon_entry = {}
        for dtype, columns in (
            ("iperf", feature_dict["iperf"]),
            ("tcpdump", feature_dict["tcpdump"]),
            ("warning", feature_dict["warning"]),
        ):
            payload = raw_entry.get(dtype, {})
            if payload:
                anon_entry[dtype] = {
                    key: normalize_numeric_df(df, columns)
                    for key, df in payload.items()
                }
            else:
                filler = make_empty_frame(columns) if dtype == "warning" else make_zero_frame(columns)
                anon_entry[dtype] = {0: filler}
        anonymized_data[anon_idx] = anon_entry

    for anon_idx in range(len(shuffled_nodes), ANON_NODE_COUNT):
        anonymized_data[anon_idx] = {
            "iperf": {0: make_zero_frame(feature_dict["iperf"])},
            "tcpdump": {0: make_zero_frame(feature_dict["tcpdump"])},
            "warning": {0: make_empty_frame(feature_dict["warning"])},
        }

    fault_label = build_fault_label(sample.get("fault_dict", {}), anonymized_positions, is_adhoc)
    fault_node_ordinal = build_fault_node_ordinal(sample, anonymized_positions)
    if sample["fault_nodes"] and not fault_node_ordinal:
        raise ValueError(f"Fault node missing from the selected topology: {total_fault_type}/{fault_index}")
    node_mapping = {
        anon_idx: shuffled_nodes[anon_idx] if anon_idx < len(shuffled_nodes) else None
        for anon_idx in ANON_NODE_IDS
    }

    return {
        "data": anonymized_data,
        "fault_label": fault_label,
        "fault_node_ordinal": fault_node_ordinal,
        "node_mapping": node_mapping,
        "selected_bss_ap": selected_ap,
        "selected_bss_nodes": selected_nodes,
        "fault_nodes_original": sample.get("fault_nodes", []),
    }


def anonymize_data_dict(raw_dict, seed, is_adhoc=False):
    feature_dict = {
        "iperf": list(raw_dict["feature"]["iperf"] or full_label),
        "tcpdump": list(raw_dict["feature"]["tcpdump"] or []),
        "warning": list(raw_dict["feature"]["warning"] or DEFAULT_WARNING_COLUMNS),
    }
    anonymized = {"feature": feature_dict, "data": {}}

    for total_fault_type, samples in raw_dict["data"].items():
        anonymized["data"][total_fault_type] = {}
        for fault_index, sample in samples.items():
            anonymized["data"][total_fault_type][fault_index] = anonymize_sample(
                sample,
                total_fault_type,
                fault_index,
                feature_dict,
                seed,
                is_adhoc,
            )

    return anonymized


def print_summary(data_dict):
    major_counter = {}
    for total_fault_type, samples in data_dict["data"].items():
        match = re.search(r"fault_([a-zA-Z]+)", total_fault_type)
        major = match.group(1) if match else "Normal"
        major_counter.setdefault(major, 0)
        major_counter[major] += len(samples)

    print("\n===== Fault Type Count =====")
    for key, value in sorted(major_counter.items()):
        print(f"{key}: {value}")


def main():
    args = parse_args()
    root_dir = args.root_dir.absolute()
    output = args.output_pkl or OUTPUTS / "preprocessing" / args.dataset / "network_data_anonymized.pkl"
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a fresh --output-pkl.")
    raw_dict = build_raw_data_dict(root_dir)
    anonymized = anonymize_data_dict(raw_dict, args.seed, is_adhoc=args.dataset == "adhoc")
    print_summary(anonymized)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        pickle.dump(anonymized, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"saved {output}")


if __name__ == "__main__":
    main()
