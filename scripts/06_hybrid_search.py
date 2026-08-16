"""Combine BM25 and Pinecone rankings with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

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
    paper_vector_id,
    parse_matches,
    shorten,
    top_indices,
)


TOP_K = 10
OUTPUT_K = 5
DEFAULT_RRF_K = 60
QUERIES = (
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
)
TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).casefold())


def lexical_text(row: Any, include_authors: bool = False) -> str:
    parts = [str(row.title), str(row.abstract)]
    if include_authors:
        parts.append(str(row.authors))
    return " ".join(parts)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("RRF k не може бути від'ємним.")
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, document_id in enumerate(ranking, start=1):
            if document_id in seen:
                continue
            seen.add(document_id)
            scores[document_id] += 1.0 / (k + rank)
            best_rank[document_id] = min(best_rank.get(document_id, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best_rank[item[0]], item[0]))


def dataframe_result(
    frame: pd.DataFrame,
    row_number: int,
    score: float,
) -> dict[str, Any]:
    row = frame.iloc[row_number]
    return {
        "id": paper_vector_id(row_number),
        "score": float(score),
        "title": str(row["title"]),
        "authors": str(row["authors"]),
        "category": str(row["category"]),
        "year": int(row["year"]),
        "snippet": str(row["abstract"]),
    }


def row_number_from_vector_id(vector_id: str, frame_length: int) -> int:
    if not vector_id.startswith("paper_"):
        raise ValueError(f"Неочікуваний Pinecone id: {vector_id}")
    row_number = int(vector_id.removeprefix("paper_"))
    if row_number < 0 or row_number >= frame_length:
        raise IndexError(f"Pinecone id поза межами parquet: {vector_id}")
    return row_number


def bm25_search(
    frame: pd.DataFrame,
    bm25: BM25Okapi,
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=np.float64)
    return [
        dataframe_result(frame, row_number, scores[row_number])
        for row_number in top_indices(scores, top_k, largest=True)
    ]


def vector_search(
    frame: pd.DataFrame,
    index,
    model,
    query: str,
    top_k: int,
    expected_corpus_hash: str,
) -> list[dict[str, Any]]:
    response = index.query(
        namespace=PAPERS_NAMESPACE,
        vector=encode_query(model, query).tolist(),
        top_k=top_k,
        include_metadata=True,
        include_values=False,
    )
    results: list[dict[str, Any]] = []
    for match in parse_matches(response):
        row_number = row_number_from_vector_id(match["id"], len(frame))
        local_row = frame.iloc[row_number]
        metadata = match["metadata"]
        if metadata.get("corpus_sha256") != expected_corpus_hash:
            raise RuntimeError(
                "Pinecone містить вектори іншої версії corpus. "
                "Повторно виконайте scripts/03_load_to_pinecone.py."
            )
        if str(metadata.get("arxiv_id", "")) != str(local_row["id"]):
            raise RuntimeError(
                f"Pinecone id {match['id']} не відповідає локальному arXiv id."
            )
        if metadata.get("document_sha256") != document_sha256(local_row):
            raise RuntimeError(
                f"Metadata Pinecone не відповідає документу {local_row['id']}."
            )
        results.append(dataframe_result(frame, row_number, match["score"]))
    return results


def hybrid_search(
    frame: pd.DataFrame,
    bm25_results: list[dict[str, Any]],
    vector_results: list[dict[str, Any]],
    rrf_k: int,
    output_k: int,
) -> list[dict[str, Any]]:
    fused = reciprocal_rank_fusion(
        [
            [item["id"] for item in bm25_results],
            [item["id"] for item in vector_results],
        ],
        k=rrf_k,
    )
    return [
        dataframe_result(
            frame,
            row_number_from_vector_id(vector_id, len(frame)),
            score,
        )
        for vector_id, score in fused[:output_k]
    ]


def print_method(label: str, results: list[dict[str, Any]], score_label: str) -> None:
    print(f"\n--- {label} ---")
    for rank, item in enumerate(results, start=1):
        print(
            f"{rank}. {score_label}={item['score']:.6f} | "
            f"[{item['category']}, {item['year']}] {item['title']}"
        )
        print(f"   authors: {shorten(item['authors'], 140)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-depth", type=int, default=TOP_K)
    parser.add_argument("--output-k", type=int, default=OUTPUT_K)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--include-authors",
        action="store_true",
        help=(
            "Додати authors до обов'язкового BM25 corpus title + abstract "
            "як окремий розширений експеримент."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.candidate_depth <= 0 or args.output_k <= 0:
        raise ValueError("candidate-depth і output-k мають бути додатними.")
    if args.candidate_depth < args.output_k:
        raise ValueError("candidate-depth має бути не меншим за output-k.")
    if args.rrf_k < 0:
        raise ValueError("rrf-k не може бути від'ємним.")

    frame = load_dataframe()
    load_embedding_bundle(frame)
    corpus_hash = corpus_sha256(frame)
    include_authors = args.include_authors
    tokenized_corpus = [
        tokenize(lexical_text(row, include_authors=include_authors))
        for row in frame.itertuples(index=False)
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    print(
        "BM25 fields: title + abstract"
        + (" + authors" if include_authors else "")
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

    for query in QUERIES:
        print(f"\n{'=' * 80}\nQUERY: {query}\n{'=' * 80}")
        bm25_candidates = bm25_search(frame, bm25, query, args.candidate_depth)
        vector_candidates = vector_search(
            frame,
            index,
            model,
            query,
            args.candidate_depth,
            corpus_hash,
        )
        hybrid = hybrid_search(
            frame,
            bm25_candidates,
            vector_candidates,
            rrf_k=args.rrf_k,
            output_k=args.output_k,
        )
        print_method(
            f"BM25 top-{args.output_k}",
            bm25_candidates[: args.output_k],
            "bm25",
        )
        print_method(
            f"Vector top-{args.output_k}",
            vector_candidates[: args.output_k],
            "cosine",
        )
        print_method(f"Hybrid RRF top-{args.output_k}", hybrid, "rrf")

        individual_top5 = {
            item["id"]
            for item in bm25_candidates[: args.output_k]
            + vector_candidates[: args.output_k]
        }
        hybrid_only = [item["id"] for item in hybrid if item["id"] not in individual_top5]
        print(f"Hybrid-only відносно обох окремих top-5: {hybrid_only}")

        hybrid_k1 = hybrid_search(
            frame,
            bm25_candidates,
            vector_candidates,
            rrf_k=1,
            output_k=args.output_k,
        )
        hybrid_k60 = hybrid_search(
            frame,
            bm25_candidates,
            vector_candidates,
            rrf_k=60,
            output_k=args.output_k,
        )
        print(f"RRF k=1 ids:  {[item['id'] for item in hybrid_k1]}")
        print(f"RRF k=60 ids: {[item['id'] for item in hybrid_k60]}")


if __name__ == "__main__":
    main()
