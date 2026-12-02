"""Export the original node-state prompts and import responses without credentials."""

import json
import re
from pathlib import Path

import numpy as np

from .data import NODES, STATES, read_archive
from .state_rules import FEATURE_NAMES

LEVELS = ("normal", "slight", "moderate", "high", "extreme")
WARNING_TITLES = {
    0: "Test", 1: "Restart", 2: "Signal anomaly", 3: "Low RSSI",
    4: "Poor signal quality", 5: "Connection disconnected", 6: "Excessive delay",
    7: "Packet loss", 8: "Excessive jitter", 9: "Insufficient memory", 10: "CPU overload",
    11: "Message send failure", 12: "Server exception", 13: "Server terminated",
}


def field_name(name):
    code = re.fullmatch(r"WarnCode(\d+)_Level\d+", name)
    if code:
        return f"{name} ({WARNING_TITLES.get(int(code[1]), 'Unknown warning code')})"
    return name


def deviation_labels(train, observations):
    reference = train.reshape(-1, train.shape[-1])
    mean, sd = reference.mean(axis=0), reference.std(axis=0)
    z = np.abs((observations - mean) / np.maximum(sd, 1e-8))
    labels = np.searchsorted([1.0, 2.0, 5.0, 10.0], z, side="right")
    zero_mean = np.abs(mean) <= 1e-12
    labels[:, :, zero_mean] = np.where(np.abs(observations[:, :, zero_mean] * 10.0) < 1e-8, 0, 3)
    return np.asarray(LEVELS)[labels]


def prepare_prompts(data, fields, modality, partition, output, limit=None):
    part = data[partition]
    train = data["train"]
    norm = train["types"] == "Normal"
    if not norm.any():
        raise ValueError("The training partition needs Normal samples for the deviation reference.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Choose a fresh --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("node_state_prompt.txt").read_text(encoding="utf-8")
    samples = np.nan_to_num(part["observations"][modality][:limit].astype(np.float64),
                            nan=0.0, posinf=0.0, neginf=0.0)
    normal = np.nan_to_num(train["observations"][modality][norm].astype(np.float64),
                           nan=0.0, posinf=0.0, neginf=0.0)
    deviations = deviation_labels(normal, samples)
    requests = np.full((len(samples), NODES), -1, dtype=np.int64)
    request_count = 0
    with (output / "requests.jsonl").open("x", encoding="utf-8") as stream:
        for row, sample in enumerate(samples):
            for slot in np.flatnonzero(part["mask"][row]):
                # In the original pipeline, all-zero input slots receive zero scores.
                if np.all(np.abs(sample[slot]) < 1e-12):
                    continue
                context = [
                    f"Node id: {slot + 1}", f"Input mode: {modality}", f"=== Modality: {modality} ===",
                    *(f"{field_name(name)}: deviation_label={level}"
                      for name, level in zip(fields[modality], deviations[row, slot])),
                ]
                content = template.replace("{node_context}", "\n".join(context))
                request = {"request_id": request_count, "messages": [{"role": "user", "content": content}]}
                stream.write(json.dumps(request, ensure_ascii=False) + "\n")
                requests[row, slot] = request_count
                request_count += 1
    np.savez_compressed(output / "prompt_index.npz", ids=part["hashes"][:limit], requests=requests)
    return request_count


def import_scores(prompt_index, responses, destination, allow_incomplete=False):
    index = read_archive(prompt_index)
    ids, requests = index["ids"], index["requests"]
    if requests.shape != (len(ids), NODES) or len(set(ids)) != len(ids):
        raise ValueError("Invalid prompt index dimensions or duplicated sample IDs.")
    expected = {
        int(req): (row, slot)
        for row, values in enumerate(requests) for slot, req in enumerate(values) if req >= 0
    }
    if len(expected) != (requests >= 0).sum():
        raise ValueError("Duplicated request IDs in the prompt index.")
    scores = np.zeros((len(ids), NODES, STATES), dtype=np.float64)
    seen = set()
    with responses.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            response = json.loads(line)
            req = response["request_id"]
            if type(req) is not int or req not in expected or req in seen:
                raise ValueError(f"Unexpected or repeated request ID on line {line_number}.")
            row, slot = expected[req]
            if response["node_id"] != slot + 1:
                raise ValueError(f"Anonymous node ID mismatch on line {line_number}.")
            values = [response["features"][name] for name in FEATURE_NAMES]
            if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
                raise ValueError(f"Invalid state score on line {line_number}.")
            scores[row, slot] = values
            seen.add(req)
    missing = set(expected) - seen
    if missing and not allow_incomplete:
        raise ValueError(f"{len(missing)} responses are missing.")
    keep = np.ones(len(ids), dtype=bool)
    for req in missing:
        keep[expected[req][0]] = False
    if not keep.any():
        raise ValueError("No complete samples remain.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, ids=ids[keep], scores=scores[keep])
    return int(keep.sum())
