"""Frozen original rule functions, extracted without importing mutable prompts.
Source: python_scripts/analysis/compute_semantic_feature.py.
Only FEATURE_NAMES is pinned to the historical ten-column output.
"""
import re

FEATURE_NAMES = ['stutter_symptom_score', 'interruption_symptom_score', 'delay_severity_score', 'packet_loss_severity_score', 'jitter_severity_score', 'poor_signal_quality_score', 'hardware_issue_score', 'network_issue_score', 'application_issue_score', 'high_system_load']

WARNING_CODE_PATTERN = re.compile('WarnCode(\\d+)_Level\\d+')
WARNING_CODE_FEATURE_MAP = {0: [], 1: ['hardware_issue_score'], 2: ['poor_signal_quality_score', 'stutter_symptom_score'], 3: ['poor_signal_quality_score', 'stutter_symptom_score'], 4: ['poor_signal_quality_score', 'stutter_symptom_score'], 5: ['network_issue_score'], 6: ['delay_severity_score'], 7: ['packet_loss_severity_score'], 8: ['jitter_severity_score'], 9: ['high_system_load'], 10: ['high_system_load'], 11: ['interruption_symptom_score', 'network_issue_score'], 12: [], 13: ['interruption_symptom_score']}
FAULT_TYPE_FEATURE_MAP = {'Normal': [], 'AppCrash': ['interruption_symptom_score', 'high_system_load'], 'AppSlowdown': ['stutter_symptom_score', 'high_system_load'], 'BeaconLoss': ['interruption_symptom_score', 'network_issue_score'], 'BufferBloat': ['stutter_symptom_score', 'network_issue_score'], 'HiddenNode': ['stutter_symptom_score', 'network_issue_score'], 'NodeCrash': ['interruption_symptom_score', 'hardware_issue_score'], 'PoorLinkQuality': ['stutter_symptom_score', 'poor_signal_quality_score'], 'ProbeFailure': ['interruption_symptom_score', 'network_issue_score'], 'QueueOverflow': ['stutter_symptom_score', 'network_issue_score'], 'RateAdaptation': ['stutter_symptom_score', 'network_issue_score'], 'TrafficOverload': ['stutter_symptom_score']}

def compute_warning_feature_max_scores() -> dict[str, float]:
    """Compute per-feature normalization constants from the warning map."""
    max_scores = {feature_name: 0.0 for feature_name in FEATURE_NAMES}
    for mapped_features in WARNING_CODE_FEATURE_MAP.values():
        for feature_name in set(mapped_features):
            if feature_name in max_scores:
                max_scores[feature_name] += 1.0
    return max_scores
WARNING_FEATURE_MAX_SCORES = compute_warning_feature_max_scores()

def extract_warning_code_counts_from_node_features(node_features: dict) -> dict[int, int]:
    """Count active warning codes from one node's feature dict."""
    counts: dict[int, int] = {}
    for feature_name, value in node_features.items():
        try:
            active = abs(float(value)) >= 1e-12
        except Exception:
            active = False
        if not active:
            continue
        match = WARNING_CODE_PATTERN.fullmatch(str(feature_name))
        if match:
            code = int(match.group(1))
            counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))

def map_fault_type_to_features(sample: dict, node_id: int | None=None) -> set[str]:
    """Map sample fault type to semantic features, optionally only on the fault node."""
    fault_type = str(sample.get('actual_fault_type', ''))
    if node_id is not None:
        actual_fault_node = int(sample.get('actual_fault_node', 0))
        node_label = int(node_id) + 1
        if actual_fault_node != node_label:
            return set()
    return set(FAULT_TYPE_FEATURE_MAP.get(fault_type, []))

def feature_map_from_active_features(active_features: set[str]) -> dict[str, float]:
    """Build a binary semantic feature map from active feature names."""
    return {feature_name: 1.0 if feature_name in active_features else 0.0 for feature_name in FEATURE_NAMES}

def normalized_warning_feature_map(warning_code_counts: dict[int, int]) -> dict[str, float]:
    """Map warning events to normalized semantic evidence scores."""
    raw_feature_scores = {feature_name: 0.0 for feature_name in FEATURE_NAMES}
    for warning_code, count in warning_code_counts.items():
        for feature_name in WARNING_CODE_FEATURE_MAP.get(warning_code, []):
            raw_feature_scores[feature_name] += float(count)
    return {feature_name: raw_feature_scores[feature_name] / WARNING_FEATURE_MAX_SCORES[feature_name] if WARNING_FEATURE_MAX_SCORES[feature_name] > 0.0 else 0.0 for feature_name in FEATURE_NAMES}

def fault_type_feature_map(sample: dict, node_id: int | None=None) -> dict[str, float]:
    """Map fault type to deterministic binary semantic scores."""
    return feature_map_from_active_features(map_fault_type_to_features(sample, node_id=node_id))

def capped_sum_feature_maps(warning_feature_map: dict[str, float], fault_feature_map: dict[str, float]) -> dict[str, float]:
    """Combine normalized warning scores and binary fault scores with an upper bound of 1."""
    return {feature_name: min(1.0, warning_feature_map.get(feature_name, 0.0) + fault_feature_map.get(feature_name, 0.0)) for feature_name in FEATURE_NAMES}

def build_node_semantic_feature_maps(sample: dict, node_order: list[int]) -> tuple[dict[int, list[int]], dict[int, dict[str, float]]]:
    """Build one hybrid semantic feature map per node.

    Warning-code features are assigned to the node where they appear. Fault-type
    features are added only to the actual fault node.
    """
    per_node_features = sample.get('per_node_features', {})
    warning_codes_by_node: dict[int, list[int]] = {}
    feature_maps_by_node: dict[int, dict[str, float]] = {}
    for node_id in node_order:
        node_features = per_node_features.get(node_id) or per_node_features.get(str(node_id)) or {}
        warning_code_counts = extract_warning_code_counts_from_node_features(node_features)
        warning_codes = sorted(warning_code_counts)
        warning_codes_by_node[int(node_id)] = warning_codes
        feature_maps_by_node[int(node_id)] = capped_sum_feature_maps(normalized_warning_feature_map(warning_code_counts), fault_type_feature_map(sample, node_id=node_id))
    return (warning_codes_by_node, feature_maps_by_node)
