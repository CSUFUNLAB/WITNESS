"""Reproduce the LLM node-state, distillation and reasoning evaluation stages."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from methods.LLM.consistency import assess
from methods.LLM.data import ASSETS, FAMILIES, load_scores, load_split, read_archive
from methods.LLM.distill import STUDENTS, run_distillation
from methods.LLM.prompts import import_scores, prepare_prompts
from methods.LLM.reference import predict_reference, train_reference
from witness_data import MODALITIES, OUTPUTS, PARTITIONS, file_hash, processed_dir


def write_json(destination, result):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_assets(directory):
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["assets_sha256"].items():
        if file_hash(ASSETS / name) != expected:
            raise ValueError(f"Asset checksum mismatch: {name}")
    for name, expected in manifest["ml_input_sha256"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Published H2H input checksum mismatch: {name}")
    print("Published H2H split and LLM assets verified.")


def run_reasoning(args, data, fields):
    refs = predict_reference(data, fields, args.weights)
    cells = [f"{model}_{modality}" for model in args.models for modality in args.modalities]
    if args.scores and len(cells) != 1:
        raise ValueError("Use exactly one model and modality with --scores.")
    results = {}
    for cell in dict.fromkeys(cells):
        if args.scores:
            merged = {"ids": [], "scores": []}
            for path in args.scores:
                archive = load_scores(path)
                for key in merged:
                    merged[key].append(archive[key])
            scores = {key: np.concatenate(chunks) for key, chunks in merged.items()}
            if len(set(scores["ids"])) != len(scores["ids"]):
                raise ValueError("Custom score files overlap.")
        else:
            scores = load_scores(ASSETS / "h2h_reasoning_scores.npz", cell)
        row = assess(data, refs, scores)
        results[cell] = row
        print(f"{cell:16} WEF1={row['micro']['WEF1']:.4f} "
              f"(calibrate {row['calibration_samples']}; test {row['test_samples']})")
    write_json(args.output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=processed_dir("h2h", "ML"))
    parser.add_argument("--layout", type=Path, default=ASSETS / "h2h_layout.npz")
    parser.add_argument("--threads", type=int, default=2)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify the shipped reference/teacher data and fixed split.")

    reference = commands.add_parser("train-reference", help="Train the observation-only reference model.")
    reference.add_argument("--output", type=Path, default=OUTPUTS / "LLM" / "reference_weights.npz")
    reference.add_argument("--epochs", type=int, default=150)

    reasoning = commands.add_parser("reasoning", help="Calibrate on train and score WEF1 on test.")
    reasoning.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    reasoning.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    reasoning.add_argument("--weights", type=Path, default=ASSETS / "h2h_reference_weights.npz")
    reasoning.add_argument("--scores", type=Path, nargs="+", help="Optional custom train/test score archives.")
    reasoning.add_argument("--output", type=Path, default=OUTPUTS / "LLM" / "reasoning.json")

    distill = commands.add_parser("distill", help="Train the student and downstream diagnostic models.")
    distill.add_argument("--model", choices=FAMILIES, required=True)
    distill.add_argument("--modality", choices=MODALITIES, required=True)
    distill.add_argument("--students", nargs="+", choices=STUDENTS, default=list(STUDENTS))
    distill.add_argument("--scores", type=Path, help="Optional custom train-only score archive.")
    distill.add_argument("--output-dir", type=Path)
    distill.add_argument("--epochs", type=int, default=150, help="Number of downstream MLP epochs.")

    prompts = commands.add_parser("prepare-prompts", help="Export label-free node prompts as JSONL.")
    prompts.add_argument("--modality", choices=MODALITIES, required=True)
    prompts.add_argument("--partition", choices=PARTITIONS, default="train")
    prompts.add_argument("--limit", type=int)
    prompts.add_argument("--output-dir", type=Path, required=True)

    imported = commands.add_parser("import-scores", help="Convert saved node responses to numeric scores.")
    imported.add_argument("--index", type=Path, required=True)
    imported.add_argument("--responses", type=Path, required=True)
    imported.add_argument("--output", type=Path, required=True)
    imported.add_argument("--allow-incomplete", action="store_true", help="Discard samples with missing responses.")

    args = parser.parse_args()
    limit = getattr(args, "limit", None)
    if args.threads < 1 or getattr(args, "epochs", 1) < 1 or (limit is not None and limit < 1):
        parser.error("Use positive --threads, --epochs and --limit values.")
    if args.command == "import-scores":
        print(f"Imported {import_scores(args.index, args.responses, args.output, args.allow_incomplete)} samples.")
        return
    if args.command == "verify":
        check_assets(args.data_dir)
        return
    torch.set_num_threads(args.threads)
    train_only = args.command == "train-reference" or (
        args.command == "prepare-prompts" and args.partition == "train"
    )
    data, fields = load_split(args.data_dir, args.layout, ("train",) if train_only else PARTITIONS)
    if args.command == "train-reference":
        train_reference(data["train"], fields, args.output, epochs=args.epochs)
    elif args.command == "reasoning":
        run_reasoning(args, data, fields)
    elif args.command == "distill":
        cell = f"{args.model}_{args.modality}"
        scores = (load_scores(args.scores) if args.scores else load_scores(ASSETS / "h2h_teacher_scores.npz", cell))
        out = args.output_dir or OUTPUTS / "LLM" / "distill" / cell
        result = run_distillation(data, args.modality, scores, out, tuple(dict.fromkeys(args.students)),
                                  args.threads, args.epochs)
        for task, metrics in result["tasks"].items():
            print(f"{task}: {metrics['f1']:.4f}")
    elif args.command == "prepare-prompts":
        n = prepare_prompts(data, fields, args.modality, args.partition, args.output_dir, args.limit)
        print(f"Exported {n} node requests to {args.output_dir}.")


if __name__ == "__main__":
    main()
