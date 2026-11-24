"""Run the baseline or retrieval-augmented multiple-choice evaluation with Ollama."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import qa_files, read_qa
from .index import Retriever

DEFAULT_MODEL = "MHKetbi/Unsloth_gemma3-4b-it:latest"


def make_messages(question: str, documents: list[str], prompt: str):
    if prompt == "rationale":
        system = "당신은 의학 객관식 정답 추출기입니다. '정답: N번, 이유: ' 형식으로 출력하세요."
        instruction = (
            "위 질문의 정답을 '정답: N번, 이유: ' 형식으로만 답하세요. "
            "지식 베이스를 참고하여 정답을 골랐다면 이유에 관련 문장을 언급하세요"
        )
    else:
        system = (
            "당신은 의학 객관식 정답 추출기입니다. 다른 설명, 분석, 인사말은 모두 생략하고 "
            "오직 '정답: N번' 형식으로 번호만 출력하세요."
        )
        instruction = "위 질문의 정답을 '정답: N번' 형식으로만 답하세요. 사족은 절대 금지합니다."
    user = f"[질문]:\n{question}\n\n{instruction}"
    if documents:
        context = "\n\n".join(documents)
        user = f"[지식 베이스]:\n{context}\n\n{user}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory of evaluation JSON files")
    parser.add_argument("--output", type=Path, required=True, help="Output prediction CSV")
    parser.add_argument("--index-dir", type=Path, help="Index built with medical_rag.index (omit for baseline)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of documents to retrieve")
    parser.add_argument("--prompt", choices=["number", "rationale"], default="number")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--device", help="Embedding model device (default: auto)")
    parser.add_argument("--limit", type=int, help="Evaluate the first N files in filename order")
    args = parser.parse_args()
    if args.top_k < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--top-k and --limit must be positive")
    if args.prompt == "rationale" and args.index_dir is None:
        parser.error("The rationale experiment requires --index-dir")

    from ollama import Client

    files = qa_files(args.test_dir)[:args.limit]
    retriever = Retriever(args.index_dir, args.device) if args.index_dir else None
    client = Client(timeout=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        predictions = Path(temp) / "predictions.csv"
        with predictions.open("w", encoding="utf-8-sig", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=["filename", "gt_answer", "pred_answer"])
            writer.writeheader()
            for i, path in enumerate(files, 1):
                question, answer = read_qa(path)
                docs = retriever.search(question, args.top_k) if retriever else []
                response = client.chat(model=args.model, messages=make_messages(question, docs, args.prompt))
                prediction = (response.message.content or "").strip()
                writer.writerow({"filename": path.name, "gt_answer": answer, "pred_answer": prediction})
                print(f"[{i}/{len(files)}] {path.name}", flush=True)
        predictions.replace(args.output)
    print(f"Wrote {len(files)} predictions to {args.output}")


if __name__ == "__main__":
    main()
