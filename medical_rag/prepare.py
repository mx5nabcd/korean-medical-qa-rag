"""Prepare training or paper evaluation records from extracted AI Hub labels."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def paper_files(source: Path, split: str) -> list[Path]:
    expected_names = {
        "train": "7477f22d72ec1922bf849e99bf19e11bf576b72f283e2d9b2d3ca56c86069302",
        "test": "15637478e144dc884b963a3405491f34a5c040e16d04b03c2410aa56a6b86faa",
    }
    files = sorted(source.rglob("*.json"), key=lambda path: path.name)
    names = "\n".join(path.name for path in files)
    if hashlib.sha256(names.encode("utf-8")).hexdigest() != expected_names[split]:
        raise ValueError(f"Unexpected JSON filename list for the paper {split} split. "
                         "Use the complete extracted internal medicine labeling archive.")
    if split == "train":
        # The historical validation sample used no seed. Positions refer to the
        # full list of basenames sorted above, starting at one.
        manifest = Path(__file__).with_name("train_holdout_positions.txt")
        holdout = set(map(int, manifest.read_text(encoding="ascii").split()))
        files = [path for index, path in enumerate(files, 1) if index not in holdout]
    return files


def prepare(source: Path, output: Path, split: str | None) -> int:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise ValueError(f"Input directory does not exist: {source}")
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the input directory.")
    files = paper_files(source, split) if split else sorted(source.glob("*.json"))
    if not files:
        raise ValueError(f"No JSON files found in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "records"
        staged.mkdir()
        written = 0
        for path in files:
            with path.open(encoding="utf-8-sig") as handle:
                try:
                    item = json.load(handle)
                except ValueError as exc:
                    raise ValueError(f"{path.name}: invalid JSON") from exc
            if not isinstance(item, dict) or not all(
                isinstance(item.get(key), str) for key in ("question", "answer")
            ):
                raise ValueError(f"{path.name}: expected string fields question and answer")

            if split == "test":
                if not re.match(r"^\d+[\).]", item["answer"].strip()):
                    continue
            elif "?" in item["question"]:
                # Apply the historical train rule only at an ASCII question mark.
                item["question"] = item["question"].partition("?")[0] + "?"
                item["answer"] = re.sub(r"^\d+\)\s*", "", item["answer"])
            with (staged / path.name).open("w", encoding="utf-8") as handle:
                json.dump(item, handle, ensure_ascii=False, indent=2)
            written += 1
        if split and written != {"train": 9299, "test": 998}[split]:
            raise ValueError(f"Unexpected number of records for paper {split}: {written}")
        staged.rename(output)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Directory of source JSON records")
    parser.add_argument("--output", required=True, type=Path, help="New directory for prepared JSON")
    parser.add_argument("--paper-split", choices=("train", "test"),
                        help="Recreate a paper split from the corresponding complete extracted "
                             "TL (train) or VL (test) internal medicine archive")
    args = parser.parse_args()
    try:
        count = prepare(args.input, args.output, args.paper_split)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Prepared {count} records in {args.output}")


if __name__ == "__main__":
    main()
