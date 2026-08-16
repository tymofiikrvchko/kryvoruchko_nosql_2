"""Create arxiv-papers and upload paper vectors with compact metadata."""

from __future__ import annotations

import argparse
import time
from typing import Any

from tqdm import tqdm

from common import (
    PAPERS_INDEX,
    PAPERS_NAMESPACE,
    batched_ranges,
    clear_namespace,
    corpus_sha256,
    document_sha256,
    ensure_cosine_index,
    load_dataframe,
    load_embedding_bundle,
    load_pinecone_client,
    namespace_vector_count,
    paper_vector_id,
    total_vector_count,
    wait_for_vector_count,
)


BATCH_SIZE = 200


def upsert_with_retry(index, records: list[dict[str, Any]], namespace: str) -> None:
    for attempt in range(5):
        try:
            index.upsert(vectors=records, namespace=namespace)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Явно очистити assignment namespace перед upsert.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size має бути додатним.")
    frame = load_dataframe()
    embeddings = load_embedding_bundle(frame)
    corpus_hash = corpus_sha256(frame)
    batches = list(batched_ranges(len(frame), args.batch_size))
    pc = load_pinecone_client()

    print(
        f"Ціль: index={PAPERS_INDEX}, namespace={PAPERS_NAMESPACE}, "
        f"vectors={len(frame):,}"
    )
    index = ensure_cosine_index(pc, PAPERS_INDEX)
    existing_count = namespace_vector_count(index, PAPERS_NAMESPACE)
    if args.reset:
        clear_namespace(index, PAPERS_NAMESPACE)
    elif existing_count > len(frame):
        raise RuntimeError(
            f"У namespace вже {existing_count} векторів. "
            "Для свідомої повної заміни використайте --reset."
        )

    for start, end in tqdm(batches, desc="Upsert статей", unit=" batch"):
        records: list[dict[str, Any]] = []
        for row_number in range(start, end):
            row = frame.iloc[row_number]
            records.append(
                {
                    "id": paper_vector_id(row_number),
                    "values": embeddings[row_number].tolist(),
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "abstract": str(row["abstract"])[:500],
                        "authors": str(row["authors"])[:200],
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                        "corpus_sha256": corpus_hash,
                        "document_sha256": document_sha256(row),
                    },
                }
            )
        upsert_with_retry(index, records, PAPERS_NAMESPACE)

    namespace_count = wait_for_vector_count(
        index,
        PAPERS_NAMESPACE,
        expected=len(frame),
    )
    total_count = total_vector_count(index)
    print(f"Векторів у namespace: {namespace_count:,}")
    print(f"Загальна кількість векторів в індексі: {total_count:,}")


if __name__ == "__main__":
    main()
