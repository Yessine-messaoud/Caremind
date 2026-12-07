"""Freeze an evaluation dataset: record its SHA-256 in eval/datasets/MANIFEST.json.

    uv run python eval/freeze_dataset.py dev
    uv run python eval/freeze_dataset.py test    # after review of test.draft.jsonl,
                                                 # renamed to test.jsonl
    uv run python eval/freeze_dataset.py dev_v2  # real corpus: after review of
                                                 # dev.v2.draft.jsonl, renamed to dev_v2.jsonl

Once frozen, a dataset must not be edited: eval/run_eval.py refuses to run on it.
"""

import argparse
from pathlib import Path

from caremind.evaluation.dataset import DATASETS, freeze_dataset

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-freeze a changed dataset (only for a documented annotation fix)",
    )
    args = parser.parse_args()
    entry = freeze_dataset(DATASETS_DIR, args.name, force=args.force)
    print(f"{args.name}: {entry.n} questions, sha256 {entry.sha256} (frozen {entry.frozen_at})")


if __name__ == "__main__":
    main()
