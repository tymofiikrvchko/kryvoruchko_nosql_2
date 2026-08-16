"""Compare fixed-word and sentence-aware chunking on long arXiv abstracts."""

from __future__ import annotations

import argparse
import re
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import (
    CHUNKS_NAMESPACE,
    VECTOR_DIM,
    batched_ranges,
    build_specter2_model,
    clear_namespace,
    encode_query,
    ensure_cosine_index,
    format_document_text,
    load_dataframe,
    load_pinecone_client,
    namespace_vector_count,
    parse_matches,
    shorten,
    wait_for_vector_count,
)


FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
TEST_QUERIES = (
    "neural network architectures for image recognition",
    "quantum field theory and particle interactions",
    "methods for optimizing reinforcement learning agents",
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


def fixed_size_chunks(text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size має бути додатним.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap має задовольняти 0 <= overlap < chunk_size.")
    words = str(text).split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    compact = " ".join(str(text).split())
    if not compact:
        return []
    return [part.strip() for part in SENTENCE_BOUNDARY.split(compact) if part.strip()]


def semantic_chunks(text: str, max_words: int = 150) -> list[str]:
    """Pack complete sentences up to max_words, splitting only overlong sentences."""

    if max_words <= 0:
        raise ValueError("max_words має бути додатним.")
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append(" ".join(current))
            current = []
            current_words = 0

    for sentence in split_sentences(text):
        words = sentence.split()
        if len(words) > max_words:
            flush()
            chunks.extend(
                " ".join(words[start : start + max_words])
                for start in range(0, len(words), max_words)
            )
            continue
        if current and current_words + len(words) > max_words:
            flush()
        current.append(sentence)
        current_words += len(words)
    flush()
    return chunks


def longest_abstracts(frame: pd.DataFrame, count: int = 30) -> pd.DataFrame:
    if count <= 0:
        raise ValueError("Кількість статей має бути додатною.")
    selected = frame.assign(
        abstract_word_count=frame["abstract"].astype(str).str.split().str.len()
    )
    return selected.nlargest(min(count, len(selected)), "abstract_word_count").copy()


def make_chunks(
    selected: pd.DataFrame,
    strategy: str,
    chunker: Callable[[str], list[str]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for paper_position, row in enumerate(selected.itertuples(index=False)):
        for chunk_number, chunk_text in enumerate(chunker(str(row.abstract))):
            items.append(
                {
                    "id": f"{strategy}_{paper_position}_{chunk_number}",
                    "embedding_text": format_document_text(row.title, chunk_text),
                    "metadata": {
                        "arxiv_id": str(row.id),
                        "title": str(row.title),
                        "chunk_text": chunk_text,
                        "chunk_number": int(chunk_number),
                        "year": int(row.year),
                        "category": str(row.category),
                    },
                }
            )
    return items


def upsert_chunks(
    index,
    items: list[dict[str, Any]],
    embeddings: np.ndarray,
    batch_size: int,
    label: str,
) -> None:
    ranges = list(batched_ranges(len(items), batch_size))
    for start, end in tqdm(ranges, desc=f"Upsert {label}", unit=" batch"):
        records = [
            {
                "id": items[position]["id"],
                "values": embeddings[position].tolist(),
                "metadata": items[position]["metadata"],
            }
            for position in range(start, end)
        ]
        for attempt in range(5):
            try:
                index.upsert(vectors=records, namespace=CHUNKS_NAMESPACE)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)


def search_chunks(
    index,
    model,
    query: str,
    expected_items: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    response = index.query(
        namespace=CHUNKS_NAMESPACE,
        vector=encode_query(model, query).tolist(),
        top_k=top_k,
        include_metadata=True,
        include_values=False,
    )
    matches = parse_matches(response)
    expected_by_id = {item["id"]: item["metadata"] for item in expected_items}
    for match in matches:
        expected = expected_by_id.get(match["id"])
        if expected is None:
            raise RuntimeError(
                f"Pinecone повернув застарілий або невідомий chunk id: {match['id']}"
            )
        actual = match["metadata"]
        comparable_actual = {
            **actual,
            "chunk_number": int(actual.get("chunk_number", -1)),
            "year": int(actual.get("year", -1)),
        }
        if any(comparable_actual.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                f"Chunk {match['id']} у Pinecone не відповідає локальній версії."
            )
    return matches


def print_chunk_results(label: str, query: str, matches: list[dict[str, Any]]) -> None:
    print(f"\n--- {label}; query={query!r} ---")
    for rank, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        chunk_number = metadata.get("chunk_number", "?")
        if isinstance(chunk_number, (int, float)):
            chunk_number = int(chunk_number)
        print(
            f"{rank}. score={match['score']:.6f} | "
            f"{metadata.get('title', '')} | chunk={chunk_number}"
        )
        print(f"   {shorten(str(metadata.get('chunk_text', '')), 260)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=1,
        help="Безпечний батч для SPECTER2 на Mac із 8 GB RAM.",
    )
    parser.add_argument("--upsert-batch-size", type=int, default=200)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Явно очистити namespaces перед повторним upsert.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if (
        args.embedding_batch_size <= 0
        or args.upsert_batch_size <= 0
        or args.cpu_threads <= 0
    ):
        raise ValueError("Розміри батчів і cpu-threads мають бути додатними.")

    import torch

    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    selected_device = args.device
    if selected_device is None:
        if torch.backends.mps.is_available():
            selected_device = "mps"
        elif torch.cuda.is_available():
            selected_device = "cuda"
        else:
            selected_device = "cpu"

    frame = load_dataframe()
    selected = longest_abstracts(frame, args.articles)
    fixed_items = make_chunks(
        selected,
        "fixed",
        lambda text: fixed_size_chunks(text, args.chunk_size, args.overlap),
    )
    semantic_items = make_chunks(
        selected,
        "semantic",
        lambda text: semantic_chunks(text, args.chunk_size),
    )
    if not fixed_items or not semantic_items:
        raise RuntimeError("Не вдалося створити чанки.")

    print(f"Обрано найдовших статей: {len(selected)}")
    print(
        "Діапазон довжини abstract: "
        f"{int(selected['abstract_word_count'].min())}.."
        f"{int(selected['abstract_word_count'].max())} слів"
    )
    print(
        f"Fixed chunks: {len(fixed_items)} "
        f"(size={args.chunk_size}, overlap={args.overlap})"
    )
    print(f"Sentence-aware chunks: {len(semantic_items)} (max={args.chunk_size})")
    print(f"Приклад fixed: {shorten(fixed_items[0]['metadata']['chunk_text'], 300)}")
    print(
        "Приклад sentence-aware: "
        f"{shorten(semantic_items[0]['metadata']['chunk_text'], 300)}"
    )

    model = build_specter2_model(device=selected_device)
    print(
        f"Безпечний режим: device={model.device}, "
        f"embedding_batch_size={args.embedding_batch_size}, "
        f"cpu_threads={args.cpu_threads}"
    )
    encoded_groups: dict[str, np.ndarray] = {}
    for label, items in (
        ("fixed", fixed_items),
        ("semantic", semantic_items),
    ):
        embeddings = model.encode(
            [item["embedding_text"] for item in items],
            batch_size=args.embedding_batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape != (len(items), VECTOR_DIM):
            raise ValueError(f"Неочікувана форма {label}: {embeddings.shape}")
        if not np.isfinite(embeddings).all():
            raise ValueError(f"Ембеддинги {label} містять NaN або infinity.")
        encoded_groups[label] = embeddings

    # Remote data is touched only after all local validation and encoding pass.
    pc = load_pinecone_client()
    fixed_index = ensure_cosine_index(pc, FIXED_INDEX)
    semantic_index = ensure_cosine_index(pc, SEMANTIC_INDEX)
    for label, index, items in (
        ("fixed", fixed_index, fixed_items),
        ("semantic", semantic_index, semantic_items),
    ):
        existing_count = namespace_vector_count(index, CHUNKS_NAMESPACE)
        if args.reset:
            clear_namespace(index, CHUNKS_NAMESPACE)
        elif existing_count > len(items):
            raise RuntimeError(
                f"У {label} namespace вже {existing_count} vectors, "
                f"а нових chunks {len(items)}. Використайте --reset для заміни."
            )
        embeddings = encoded_groups[label]
        upsert_chunks(index, items, embeddings, args.upsert_batch_size, label)
        count = wait_for_vector_count(
            index,
            CHUNKS_NAMESPACE,
            expected=len(items),
        )
        print(f"{label}: завантажено {count} чанків")

    for query in TEST_QUERIES:
        print_chunk_results(
            "Fixed-size",
            query,
            search_chunks(fixed_index, model, query, fixed_items),
        )
        print_chunk_results(
            "Sentence-aware",
            query,
            search_chunks(semantic_index, model, query, semantic_items),
        )


if __name__ == "__main__":
    main()
