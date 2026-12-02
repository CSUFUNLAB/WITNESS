import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent

if not __package__:
    sys.path.insert(0, str(SCRIPT_DIR.parents[1]))

from witness_data import DATA, OUTPUTS, SCENARIOS, processed_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=SCENARIOS,
        default="h2h",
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
        "--split-dir",
        type=Path,
        help="ML directory with the fixed train/ and test/ membership.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help=(
            "Directory for generated TS numpy files. Defaults to "
            "methods/outputs/preprocessing/<dataset>/TS."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_pkl = (args.input_pkl or DATA / args.dataset / "network_data_anonymized.pkl").resolve()
    split_dir = (args.split_dir or processed_dir(args.dataset, "ML")).resolve()
    save_dir = (args.save_dir or OUTPUTS / "preprocessing" / args.dataset / "TS").resolve()
    if save_dir.exists() and any(save_dir.iterdir()):
        raise FileExistsError(f"{save_dir} is not empty. Choose a fresh --save-dir.")

    print("Step 1/2: concatenating temporal sequences ...")
    concat_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "preprocess_concat.py"),
        "--input-pkl",
        str(input_pkl),
        "--split-dir",
        str(split_dir),
        "--save-dir",
        str(save_dir),
    ]
    subprocess.run(concat_cmd, check=True)

    print("Step 2/2: cleaning and normalizing concatenated sequences ...")
    finalize_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "preprocess_finalize.py"),
        "--save-dir",
        str(save_dir),
    ]
    subprocess.run(finalize_cmd, check=True)

    print(f"TS preprocess pipeline finished. output={save_dir}")


if __name__ == "__main__":
    main()
