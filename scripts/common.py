"""Shared, side-effect-free helpers for the assignment scripts."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "arxiv_subset.parquet"
EMBEDDINGS_PATH = PROJECT_ROOT / "embeddings" / "embeddings.npy"
MANIFEST_PATH = PROJECT_ROOT / "embeddings" / "manifest.json"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
PAPERS_INDEX = "arxiv-papers"
PAPERS_NAMESPACE = "coursework-papers"
CHUNKS_NAMESPACE = "coursework-chunks"
EXPECTED_COLUMNS = {"id", "title", "abstract", "authors", "year", "category"}
CORPUS_COLUMNS = ("id", "title", "abstract", "authors", "year", "category")


def require_file(path: Path, generated_by: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Не знайдено {path}. Спочатку виконайте {generated_by}."
        )


def load_dataframe(path: Path = DATA_PATH) -> pd.DataFrame:
    require_file(path, "scripts/01_prepare_data.py")
    frame = pd.read_parquet(path).reset_index(drop=True)
    missing = EXPECTED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"У parquet немає обов'язкових полів: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Parquet не містить жодної статті.")
    if frame["id"].duplicated().any():
        raise ValueError("Поле id у parquet має бути унікальним.")
    return frame


def load_embeddings(
    expected_rows: int | None = None,
    path: Path = EMBEDDINGS_PATH,
) -> np.ndarray:
    require_file(path, "scripts/02_embed.py")
    embeddings = np.load(path, allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Очікується масив (N, {VECTOR_DIM}), отримано {embeddings.shape}."
        )
    if expected_rows is not None and len(embeddings) != expected_rows:
        raise ValueError(
            "Кількість ембеддингів не збігається з кількістю статей: "
            f"{len(embeddings)} != {expected_rows}."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Масив ембеддингів містить NaN або infinity.")
    return np.asarray(embeddings, dtype=np.float32)


def ordered_id_sha256(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for arxiv_id in frame["id"].astype(str):
        digest.update(arxiv_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def document_sha256(row: Any) -> str:
    """Hash every field that identifies the local text and its metadata."""

    def value(name: str) -> Any:
        if isinstance(row, dict):
            return row[name]
        if isinstance(row, pd.Series):
            return row[name]
        return getattr(row, name)

    payload = {
        name: int(value(name)) if name == "year" else str(value(name))
        for name in CORPUS_COLUMNS
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def corpus_sha256(frame: pd.DataFrame) -> str:
    """Hash the ordered full corpus, not only its stable arXiv identifiers."""

    digest = hashlib.sha256()
    for row in frame.loc[:, CORPUS_COLUMNS].itertuples(index=False):
        digest.update(document_sha256(row).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_embedding_manifest(frame: pd.DataFrame, path: Path = MANIFEST_PATH) -> None:
    manifest = {
        "rows": len(frame),
        "dimension": VECTOR_DIM,
        "model": MODEL_NAME,
        "pooling": "cls",
        "separator": " [SEP] ",
        "normalized": True,
        "ordered_arxiv_id_sha256": ordered_id_sha256(frame),
        "corpus_sha256": corpus_sha256(frame),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_embedding_manifest(
    frame: pd.DataFrame,
    path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    require_file(path, "scripts/02_embed.py")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "rows": len(frame),
        "dimension": VECTOR_DIM,
        "model": MODEL_NAME,
        "pooling": "cls",
        "separator": " [SEP] ",
        "normalized": True,
        "ordered_arxiv_id_sha256": ordered_id_sha256(frame),
        "corpus_sha256": corpus_sha256(frame),
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "Manifest не відповідає parquet/налаштуванням: "
            + json.dumps(mismatches, ensure_ascii=False)
        )
    return manifest


def load_embedding_bundle(frame: pd.DataFrame) -> np.ndarray:
    embeddings = load_embeddings(expected_rows=len(frame))
    validate_embedding_manifest(frame)
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        raise ValueError(
            "Ембеддинги не нормалізовані: "
            f"min_norm={norms.min():.6f}, max_norm={norms.max():.6f}."
        )
    return embeddings


def format_document_text(title: str, abstract: str) -> str:
    return f"{str(title).strip()} [SEP] {str(abstract).strip()}"


def build_specter2_model(device: str | None = None):
    """Build SPECTER2 base with the CLS pooling used by the official model card.

    ``specter2_base`` is a Transformers checkpoint rather than a packaged
    SentenceTransformer. Constructing the modules explicitly prevents the
    library's fallback to mean pooling and keeps the required
    ``SentenceTransformer.encode`` interface.
    """

    from sentence_transformers import SentenceTransformer, models

    transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(
        word_embedding_dimension=transformer.get_word_embedding_dimension(),
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
        pooling_mode_max_tokens=False,
    )
    return SentenceTransformer(modules=[transformer, pooling], device=device)


def encode_query(model, query: str) -> np.ndarray:
    query = str(query).strip()
    if not query:
        raise ValueError("Пошуковий запит не може бути порожнім.")
    vector = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (VECTOR_DIM,):
        raise ValueError(f"Неочікувана форма query-вектора: {vector.shape}")
    return vector


def load_pinecone_client():
    from dotenv import load_dotenv
    from pinecone import Pinecone

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key or api_key.startswith("<"):
        raise RuntimeError(
            "Додайте справжній PINECONE_API_KEY до локального файлу .env."
        )
    return Pinecone(api_key=api_key)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def index_names(pc) -> list[str]:
    response = pc.list_indexes()
    names_method = getattr(response, "names", None)
    if callable(names_method):
        return list(names_method())
    return [str(_field(item, "name")) for item in response]


def wait_for_index(pc, index_name: str, timeout_seconds: int = 300) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        description = pc.describe_index(index_name)
        status = _field(description, "status", {})
        if bool(_field(status, "ready", False)):
            return
        time.sleep(2)
    raise TimeoutError(f"Індекс {index_name} не став ready за {timeout_seconds} с.")


def ensure_cosine_index(pc, index_name: str):
    from pinecone import ServerlessSpec

    if index_name not in index_names(pc):
        cloud = os.environ.get("PINECONE_CLOUD", "aws")
        region = os.environ.get("PINECONE_REGION", "us-east-1")
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
    wait_for_index(pc, index_name)
    description = pc.describe_index(index_name)
    dimension = int(_field(description, "dimension", -1))
    metric = str(_field(description, "metric", "")).lower()
    if dimension != VECTOR_DIM or metric != "cosine":
        raise ValueError(
            f"Індекс {index_name} має dimension={dimension}, metric={metric}; "
            f"потрібні {VECTOR_DIM} і cosine."
        )
    return pc.Index(index_name)


def namespace_vector_count(index, namespace: str) -> int:
    stats = index.describe_index_stats()
    namespaces = _field(stats, "namespaces", {}) or {}
    namespace_stats = namespaces.get(namespace) if isinstance(namespaces, dict) else None
    return int(_field(namespace_stats, "vector_count", 0) or 0)


def total_vector_count(index) -> int:
    stats = index.describe_index_stats()
    return int(_field(stats, "total_vector_count", 0) or 0)


def clear_namespace(index, namespace: str, timeout_seconds: int = 120) -> None:
    if namespace_vector_count(index, namespace) == 0:
        return
    index.delete(delete_all=True, namespace=namespace)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if namespace_vector_count(index, namespace) == 0:
            return
        time.sleep(2)
    raise TimeoutError(f"Namespace {namespace} не очистився за {timeout_seconds} с.")


def wait_for_vector_count(
    index,
    namespace: str,
    expected: int,
    timeout_seconds: int = 180,
) -> int:
    deadline = time.monotonic() + timeout_seconds
    current = namespace_vector_count(index, namespace)
    while current != expected and time.monotonic() < deadline:
        time.sleep(2)
        current = namespace_vector_count(index, namespace)
    if current != expected:
        raise RuntimeError(
            f"У namespace {namespace} знайдено {current} векторів, очікується {expected}."
        )
    return current


def parse_matches(response: Any) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for match in _field(response, "matches", []) or []:
        parsed.append(
            {
                "id": str(_field(match, "id", "")),
                "score": float(_field(match, "score", 0.0)),
                "metadata": dict(_field(match, "metadata", {}) or {}),
            }
        )
    return sorted(parsed, key=lambda item: (-item["score"], item["id"]))


def paper_vector_id(row_number: int) -> str:
    return f"paper_{row_number}"


def batched_ranges(total: int, batch_size: int) -> Iterable[tuple[int, int]]:
    if batch_size <= 0:
        raise ValueError("batch_size має бути додатним.")
    for start in range(0, total, batch_size):
        yield start, min(start + batch_size, total)


def top_indices(values: np.ndarray, k: int, largest: bool = True) -> list[int]:
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("top_indices очікує одновимірний масив.")
    k = min(max(int(k), 0), len(values))
    order = np.argsort(-values if largest else values, kind="stable")
    return [int(index) for index in order[:k]]


def shorten(text: str, limit: int = 220) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)].rstrip() + "…"


def print_ranked_rows(
    heading: str,
    rows: Sequence[dict[str, Any]],
    score_label: str = "score",
) -> None:
    print(f"\n--- {heading} ---")
    if not rows:
        print("Результатів немає.")
        return
    for rank, item in enumerate(rows, start=1):
        print(
            f"{rank}. [{item.get('category', '?')}, {item.get('year', '?')}] "
            f"{item.get('title', '')}"
        )
        print(f"   {score_label}={float(item.get('score', 0.0)):.6f}")
        snippet = item.get("snippet")
        if snippet:
            print(f"   {shorten(str(snippet))}")
