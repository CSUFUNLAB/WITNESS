"""Entry point for the conventional baselines in methods.ML."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from methods.ML.main import main


if __name__ == "__main__":
    main()
