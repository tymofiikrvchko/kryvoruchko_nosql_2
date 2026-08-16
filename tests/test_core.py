"""Offline tests for parsing, chunking, metrics, tokenization, and RRF."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import common

import pandas as pd


def load_script(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_script("01_prepare_data.py", "prepare_data")
chunking = load_script("05_chunking.py", "chunking")
hybrid = load_script("06_hybrid_search.py", "hybrid_search")
search = load_script("04_search.py", "search")


class PrepareDataTests(unittest.TestCase):
    def test_parse_and_fallbacks(self) -> None:
        paper = {
            "id": "1234.5678",
            "title": "  A\n title ",
            "abstract": " An\tabstract. ",
            "authors_parsed": [["LeCun", "Y.", ""]],
            "categories": "cs.LG cs.AI",
            "versions": [{"created": "Mon, 2 Apr 2018 19:18:42 GMT"}],
        }
        parsed = prepare.parse_paper(paper)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["title"], "A title")
        self.assertEqual(parsed["authors"], "LeCun Y.")
        self.assertEqual(parsed["category"], "cs.LG")
        self.assertEqual(parsed["year"], 2018)
        self.assertEqual(
            prepare.extract_year({"versions": [], "update_date": "2024-03-01"}),
            2024,
        )

    def test_all_parsed_authors_are_preserved(self) -> None:
        paper = {
            "authors_parsed": [[f"Last{number}", f"First{number}", ""] for number in range(12)]
        }
        authors = prepare.format_authors(paper)
        self.assertIn("Last0 First0", authors)
        self.assertIn("Last11 First11", authors)

    def test_reservoir_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for number in range(40):
                    stream.write(
                        json.dumps(
                            {
                                "id": str(number),
                                "title": f"Title {number}",
                                "abstract": f"Abstract {number}",
                                "categories": "cs.LG",
                                "update_date": "2024-01-01",
                            }
                        )
                        + "\n"
                    )
            first, _ = prepare.collect_records(path, 8, "reservoir", 42)
            second, _ = prepare.collect_records(path, 8, "reservoir", 42)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)


class ChunkingTests(unittest.TestCase):
    def test_fixed_overlap(self) -> None:
        chunks = chunking.fixed_size_chunks(
            "zero one two three four five six seven eight nine",
            chunk_size=4,
            overlap=1,
        )
        self.assertEqual(chunks[0], "zero one two three")
        self.assertEqual(chunks[1], "three four five six")
        self.assertEqual(chunks[-1], "six seven eight nine")
        self.assertEqual(len(chunks), 3)

    def test_sentence_aware_packing(self) -> None:
        text = "One two three. Four five. Six seven eight."
        chunks = chunking.semantic_chunks(text, max_words=5)
        self.assertEqual(chunks, ["One two three. Four five.", "Six seven eight."])


class RankingTests(unittest.TestCase):
    def test_parse_matches_sorts_by_descending_score(self) -> None:
        response = {
            "matches": [
                {"id": "low", "score": 0.2, "metadata": {}},
                {"id": "high", "score": 0.9, "metadata": {}},
            ]
        }
        self.assertEqual(
            [item["id"] for item in common.parse_matches(response)],
            ["high", "low"],
        )

    def test_tokenization(self) -> None:
        self.assertEqual(
            hybrid.tokenize("BERT fine-tuning: LeCun"),
            ["bert", "fine", "tuning", "lecun"],
        )

    def test_rrf_prefers_consensus(self) -> None:
        fused = hybrid.reciprocal_rank_fusion(
            [["a", "b", "c"], ["b", "c", "d"]],
            k=60,
        )
        self.assertEqual(fused[0][0], "b")
        self.assertEqual(len({item[0] for item in fused}), len(fused))

    def test_unit_vector_metric_rankings_match(self) -> None:
        documents = np.asarray(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]],
            dtype=np.float32,
        )
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        dot = documents @ query
        cosine = dot / (np.linalg.norm(documents, axis=1) * np.linalg.norm(query))
        l2 = np.linalg.norm(documents - query, axis=1)
        self.assertEqual(list(np.argsort(-dot)), list(np.argsort(-cosine)))
        self.assertEqual(list(np.argsort(-cosine)), list(np.argsort(l2)))

    def test_corpus_hash_covers_text_not_only_ids(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "id": "1",
                    "title": "Title",
                    "abstract": "Original abstract",
                    "authors": "Author",
                    "year": 2024,
                    "category": "cs.LG",
                }
            ]
        )
        changed = frame.copy()
        changed.loc[0, "abstract"] = "Changed abstract"
        self.assertEqual(common.ordered_id_sha256(frame), common.ordered_id_sha256(changed))
        self.assertNotEqual(common.corpus_sha256(frame), common.corpus_sha256(changed))

    def test_search_match_validates_full_local_document(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "id": "1234.5678",
                    "title": "Title",
                    "abstract": "Abstract",
                    "authors": "Author",
                    "year": 2024,
                    "category": "cs.LG",
                }
            ]
        )
        corpus_hash = common.corpus_sha256(frame)
        frame_by_id = frame.set_index("id", drop=False)
        rows = search.matches_to_rows(
            [
                {
                    "id": "paper_0",
                    "score": 0.9,
                    "metadata": {
                        "arxiv_id": "1234.5678",
                        "title": "Title",
                        "abstract": "Abstract",
                        "year": 2024,
                        "category": "cs.LG",
                        "corpus_sha256": corpus_hash,
                        "document_sha256": common.document_sha256(frame.iloc[0]),
                    },
                }
            ],
            frame_by_id,
            corpus_hash,
        )
        self.assertEqual(rows[0]["title"], "Title")


if __name__ == "__main__":
    unittest.main()
