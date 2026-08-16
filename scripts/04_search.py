"""Run semantic, filtered, and local metric comparisons for arXiv papers."""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from common import (
    PAPERS_INDEX,
    PAPERS_NAMESPACE,
    build_specter2_model,
    corpus_sha256,
    document_sha256,
    encode_query,
    ensure_cosine_index,
    load_dataframe,
    load_embedding_bundle,
    load_pinecone_client,
    namespace_vector_count,
    parse_matches,
    print_ranked_rows,
    top_indices,
)


TOP_K = 5
SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"
RECENT_RL_QUERY = "reinforcement learning agents learning from rewards"
OLD_PAPERS_QUERY = "statistical methods for learning from data"


def matches_to_rows(
    matches: list[dict[str, Any]],
    frame_by_id: pd.DataFrame,
    expected_corpus_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in matches:
        metadata = match["metadata"]
        arxiv_id = str(metadata.get("arxiv_id", ""))
        if metadata.get("corpus_sha256") != expected_corpus_hash:
            raise RuntimeError(
                "Pinecone містить вектори іншої версії corpus. "
                "Повторно виконайте scripts/03_load_to_pinecone.py."
            )
        if arxiv_id not in frame_by_id.index:
            raise RuntimeError(f"Pinecone повернув невідомий arXiv id: {arxiv_id}")
        local_row = frame_by_id.loc[arxiv_id]
        if metadata.get("document_sha256") != document_sha256(local_row):
            raise RuntimeError(
                f"Metadata Pinecone не відповідає локальному документу {arxiv_id}."
            )
        full_abstract = str(local_row["abstract"])
        year = metadata.get("year", "?")
        if isinstance(year, (int, float)):
            year = int(year)
        rows.append(
            {
                "id": match["id"],
                "score": match["score"],
                "title": metadata.get("title", ""),
                "category": metadata.get("category", "?"),
                "year": year,
                "snippet": full_abstract,
            }
        )
    return rows


def pinecone_search(
    index,
    query_vector: np.ndarray,
    frame_by_id: pd.DataFrame,
    expected_corpus_hash: str,
    filter_expression: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    response = index.query(
        namespace=PAPERS_NAMESPACE,
        vector=query_vector.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        include_values=False,
        filter=filter_expression,
    )
    return matches_to_rows(
        parse_matches(response),
        frame_by_id,
        expected_corpus_hash,
    )


def local_rows(
    frame: pd.DataFrame,
    indices: list[int],
    values: np.ndarray,
) -> list[dict[str, Any]]:
    return [
        {
            "id": str(frame.iloc[index]["id"]),
            "score": float(values[index]),
            "title": str(frame.iloc[index]["title"]),
            "category": str(frame.iloc[index]["category"]),
            "year": int(frame.iloc[index]["year"]),
            "snippet": str(frame.iloc[index]["abstract"]),
        }
        for index in indices
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    frame = load_dataframe()
    embeddings = load_embedding_bundle(frame)
    corpus_hash = corpus_sha256(frame)
    frame_by_id = frame.assign(id=frame["id"].astype(str)).set_index(
        "id",
        drop=False,
    )

    pc = load_pinecone_client()
    index = ensure_cosine_index(pc, PAPERS_INDEX)
    uploaded = namespace_vector_count(index, PAPERS_NAMESPACE)
    if uploaded != len(frame):
        raise RuntimeError(
            f"У Pinecone {uploaded} векторів замість {len(frame)}. "
            "Спочатку виконайте scripts/03_load_to_pinecone.py."
        )

    model = build_specter2_model(device=args.device)

    semantic_vector = encode_query(model, SEMANTIC_QUERY)
    semantic_rows = pinecone_search(
        index,
        semantic_vector,
        frame_by_id,
        corpus_hash,
    )
    print(f"Запит: {SEMANTIC_QUERY}")
    print_ranked_rows("3.1 Чистий семантичний пошук", semantic_rows)

    cutoff_year = datetime.now().year - 4
    rl_filter = {
        "$and": [
            {"year": {"$gte": cutoff_year}},
            {"category": {"$eq": "cs.LG"}},
        ]
    }
    rl_rows = pinecone_search(
        index,
        encode_query(model, RECENT_RL_QUERY),
        frame_by_id,
        corpus_hash,
        rl_filter,
    )
    print(f"\nЗапит: {RECENT_RL_QUERY}")
    print(f"Фільтр A: year >= {cutoff_year}, category = cs.LG")
    print_ranked_rows("3.2A Recent reinforcement learning", rl_rows)

    old_filter = {"year": {"$lt": 2015}}
    old_rows = pinecone_search(
        index,
        encode_query(model, OLD_PAPERS_QUERY),
        frame_by_id,
        corpus_hash,
        old_filter,
    )
    print(f"\nЗапит: {OLD_PAPERS_QUERY}")
    print("Фільтр B: year < 2015, будь-яка категорія")
    print_ranked_rows("3.2B Старі статті", old_rows)
    print(
        "\nПорівняння фільтрів: A звужує кандидатів одночасно за часом і cs.LG; "
        "B залишає тематичне ранжування, але відсікає всі публікації 2015+."
    )

    query_vector = semantic_vector
    document_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = float(np.linalg.norm(query_vector))
    dot_scores = embeddings @ query_vector
    cosine_scores = dot_scores / (document_norms * query_norm)
    l2_distances = np.linalg.norm(embeddings - query_vector, axis=1)

    cosine_top = top_indices(cosine_scores, TOP_K, largest=True)
    dot_top = top_indices(dot_scores, TOP_K, largest=True)
    l2_top = top_indices(l2_distances, TOP_K, largest=False)

    print_ranked_rows(
        "3.3 Локальний cosine",
        local_rows(frame, cosine_top, cosine_scores),
        "cosine",
    )
    print_ranked_rows(
        "3.3 Локальний dot product",
        local_rows(frame, dot_top, dot_scores),
        "dot",
    )
    print_ranked_rows(
        "3.3 Локальна L2 distance",
        local_rows(frame, l2_top, l2_distances),
        "distance",
    )
    print(f"\nCosine top-5 == dot top-5: {cosine_top == dot_top}")
    print(f"Cosine top-5 == L2 top-5: {cosine_top == l2_top}")
    print(
        "max|cosine-dot|: "
        f"{float(np.max(np.abs(cosine_scores - dot_scores))):.8f}"
    )


if __name__ == "__main__":
    main()
