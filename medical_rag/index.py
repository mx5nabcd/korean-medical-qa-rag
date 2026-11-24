"""Build and query a cosine-similarity index of prepared training QA pairs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import qa_files, read_qa

DEFAULT_EMBEDDING_MODEL = "dragonkue/BGE-m3-ko"


def encode(model, texts: list[str], show_progress: bool = False):
    # The original LangChain embedding wrapper replaced line breaks before encoding.
    return model.encode(
        [text.replace("\n", " ") for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )


def build_index(train_dir: Path, index_dir: Path, model_name: str, device: str | None):
    import faiss
    from sentence_transformers import SentenceTransformer

    if index_dir.exists():
        raise FileExistsError(f"Choose a new directory for the index: {index_dir}")
    documents = []
    for path in qa_files(train_dir):
        question, answer = read_qa(path)
        documents.append(f"질문: {question.strip()}\n정답: {answer}")

    encoder = SentenceTransformer(model_name, device=device)
    vectors = encode(encoder, documents, show_progress=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_dir.parent) as temp:
        staging = Path(temp) / "index"
        staging.mkdir()
        faiss.write_index(index, str(staging / "index.faiss"))
        with (staging / "documents.json").open("w", encoding="utf-8") as dest:
            json.dump({"model": model_name, "documents": documents}, dest, ensure_ascii=False)
        staging.rename(index_dir)
    print(f"Indexed {index.ntotal} documents in {index_dir}")


class Retriever:
    def __init__(self, directory: Path, device: str | None):
        import faiss
        from sentence_transformers import SentenceTransformer

        with (directory / "documents.json").open(encoding="utf-8") as source:
            metadata = json.load(source)
        self.documents = metadata["documents"]
        self.index = faiss.read_index(str(directory / "index.faiss"))
        if self.index.ntotal != len(self.documents) or not self.documents:
            raise ValueError(f"Document count differs from index size or index is empty: {directory}")
        self.encoder = SentenceTransformer(metadata["model"], device=device)

    def search(self, question: str, top_k: int) -> list[str]:
        query = encode(self.encoder, [question])
        _, ids = self.index.search(query, min(top_k, self.index.ntotal))
        return [self.documents[i] for i in ids[0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True, help="Prepared training JSON directory")
    parser.add_argument("--index-dir", type=Path, required=True, help="New directory for the local index")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", help="PyTorch device, e.g. cpu or cuda (default: auto)")
    args = parser.parse_args()
    build_index(args.train_dir, args.index_dir, args.embedding_model, args.device)


if __name__ == "__main__":
    main()
