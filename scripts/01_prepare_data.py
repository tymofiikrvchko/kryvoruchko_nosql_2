"""Prepare a deterministic 10k-paper arXiv subset from the JSONL snapshot."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "arxiv-metadata-oai-snapshot.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "arxiv_subset.parquet"
MAX_RECORDS = 10_000
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")


def normalize_whitespace(value: Any) -> str:
    return " ".join(str(value or "").split())


def extract_year(paper: dict[str, Any]) -> int:
    versions = paper.get("versions") or []
    if versions and isinstance(versions[0], dict):
        match = YEAR_PATTERN.search(str(versions[0].get("created", "")))
        if match:
            return int(match.group())
    match = YEAR_PATTERN.search(str(paper.get("update_date", "")))
    return int(match.group()) if match else 2000


def format_authors(paper: dict[str, Any]) -> str:
    parsed = paper.get("authors_parsed") or []
    formatted: list[str] = []
    for entry in parsed:
        if not isinstance(entry, (list, tuple)):
            continue
        last = normalize_whitespace(entry[0]) if len(entry) > 0 else ""
        first = normalize_whitespace(entry[1]) if len(entry) > 1 else ""
        if last:
            formatted.append(f"{last} {first}".strip())
    if formatted:
        return ", ".join(formatted)
    return normalize_whitespace(paper.get("authors", ""))


def parse_paper(paper: dict[str, Any]) -> dict[str, Any] | None:
    title = normalize_whitespace(paper.get("title"))
    abstract = normalize_whitespace(paper.get("abstract"))
    arxiv_id = normalize_whitespace(paper.get("id"))
    if not title or not abstract or not arxiv_id:
        return None
    categories = normalize_whitespace(paper.get("categories", "unknown")).split()
    return {
        "id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": categories[0] if categories else "unknown",
    }


def collect_records(
    input_path: Path,
    max_records: int,
    selection: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read JSONL using either first-N or deterministic reservoir sampling."""

    if max_records <= 0:
        raise ValueError("max_records має бути додатним.")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    counters = {"lines": 0, "valid": 0, "invalid_json": 0, "skipped": 0}

    with input_path.open("r", encoding="utf-8") as source:
        progress = tqdm(source, desc="Читаємо arXiv JSONL", unit=" рядок")
        for line in progress:
            counters["lines"] += 1
            line = line.strip()
            if not line:
                counters["skipped"] += 1
                continue
            try:
                parsed_json = json.loads(line)
            except json.JSONDecodeError:
                counters["invalid_json"] += 1
                continue
            record = parse_paper(parsed_json)
            if record is None:
                counters["skipped"] += 1
                continue

            seen_index = counters["valid"]
            counters["valid"] += 1
            if len(records) < max_records:
                records.append(record)
            elif selection == "reservoir":
                replacement = rng.randint(0, seen_index)
                if replacement < max_records:
                    records[replacement] = record

            if selection == "first" and len(records) >= max_records:
                break

    if selection == "reservoir":
        records.sort(key=lambda item: item["id"])
    return records, counters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-records", type=int, default=MAX_RECORDS)
    parser.add_argument(
        "--selection",
        choices=("reservoir", "first"),
        default="reservoir",
        help=(
            "reservoir дає репрезентативні роки; first відтворює буквальний "
            "приклад із методички"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Не знайдено {input_path}. Завантажте й розпакуйте Kaggle arXiv dataset."
        )

    records, counters = collect_records(
        input_path=input_path,
        max_records=args.max_records,
        selection=args.selection,
        seed=args.seed,
    )
    if len(records) < args.max_records:
        raise RuntimeError(
            f"Знайдено лише {len(records)} валідних записів із потрібних "
            f"{args.max_records}."
        )

    frame = pd.DataFrame.from_records(
        records,
        columns=["id", "title", "abstract", "authors", "year", "category"],
    )
    if frame["id"].duplicated().any():
        duplicates = int(frame["id"].duplicated().sum())
        raise ValueError(f"У вибірці знайдено повтори arXiv id: {duplicates}.")
    frame["year"] = frame["year"].astype("int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)

    print(f"\nСтратегія вибірки: {args.selection}; seed={args.seed}")
    print(f"Прочитано рядків: {counters['lines']:,}")
    print(f"Валідних записів у джерелі: {counters['valid']:,}")
    print(f"Завантажено статей: {len(frame):,}")
    print("\nРозподіл за категоріями (топ-10):")
    print(frame["category"].value_counts().head(10).to_string())
    print("\nРозподіл за роками:")
    print(frame["year"].value_counts().sort_index().to_string())
    print("\nПриклад запису:")
    print(frame.iloc[0].to_dict())
    try:
        displayed_output = output_path.relative_to(PROJECT_ROOT)
    except ValueError:
        displayed_output = output_path
    print(f"\nЗбережено в {displayed_output}")


if __name__ == "__main__":
    main()
