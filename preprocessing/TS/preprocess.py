import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATASET = "h2h"
DEFAULT_INPUT_FILE_NAME = "network_data_anonymized.pkl"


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


def main():
    args = parse_args()
    base_dataset_dir = dataset_root(args.dataset)
    input_pkl = args.input_pkl or base_dataset_dir / DEFAULT_INPUT_FILE_NAME
    save_dir = args.save_dir or base_dataset_dir / "preprocess_data" / "TS"

    print("Step 1/2: concatenating temporal sequences ...")
    concat_cmd = [
        sys.executable,
        "preprocess_concat.py",
        "--input-pkl",
        str(input_pkl),
        "--save-dir",
        str(save_dir),
    ]
    subprocess.run(concat_cmd, cwd=SCRIPT_DIR, check=True)

    print("Step 2/2: cleaning and normalizing concatenated sequences ...")
    finalize_cmd = [
        sys.executable,
        "preprocess_finalize.py",
        "--save-dir",
        str(save_dir),
    ]
    subprocess.run(finalize_cmd, cwd=SCRIPT_DIR, check=True)

    print(f"TS preprocess pipeline finished. output={save_dir}")


if __name__ == "__main__":
    main()
