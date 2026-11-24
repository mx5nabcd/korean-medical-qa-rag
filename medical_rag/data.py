import json
from pathlib import Path


def qa_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Missing input directory: {directory}")
    files = sorted(path for path in directory.glob("*.json") if path.is_file())
    if not files:
        raise ValueError(f"No JSON files in {directory}")
    return files


def read_qa(path: Path) -> tuple[str, str]:
    with path.open(encoding="utf-8-sig") as source:
        record = json.load(source)
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a JSON object")
    question, answer = record.get("question"), record.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Missing question in {path}")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"Missing answer in {path}")
    return question, answer.strip()
