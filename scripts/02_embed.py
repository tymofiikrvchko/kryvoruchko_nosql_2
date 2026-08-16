"""Encode title/abstract pairs with SPECTER2 and save normalized vectors."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from common import (
    EMBEDDINGS_PATH,
    MODEL_NAME,
    VECTOR_DIM,
    build_specter2_model,
    corpus_sha256,
    format_document_text,
    load_dataframe,
    load_embeddings,
    ordered_id_sha256,
    write_embedding_manifest,
)


PARTIAL_PATH = EMBEDDINGS_PATH.with_name("embeddings.partial.npy")
STATE_PATH = EMBEDDINGS_PATH.with_name("embeddings.partial.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Малий безпечний батч для Mac із 8 GB RAM (типово: 1).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Наприклад cpu, mps або cuda; без значення обирається автоматично.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
        help="Максимум CPU-потоків PyTorch (типово: 2).",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Видалити лише незавершений checkpoint і почати кодування заново.",
    )
    return parser


def checkpoint_signature(frame) -> dict[str, object]:
    return {
        "rows": len(frame),
        "dimension": VECTOR_DIM,
        "model": MODEL_NAME,
        "pooling": "cls",
        "normalized": True,
        "ordered_arxiv_id_sha256": ordered_id_sha256(frame),
        "corpus_sha256": corpus_sha256(frame),
    }


def write_state(signature: dict[str, object], rows_done: int) -> None:
    payload = {**signature, "rows_done": rows_done}
    temporary = STATE_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, STATE_PATH)


def recover_finalized_checkpoint(frame, restart: bool) -> bool:
    """Recover the tiny crash window after partial -> final atomic rename."""

    if restart or not EMBEDDINGS_PATH.is_file() or not STATE_PATH.is_file():
        return False
    if PARTIAL_PATH.exists():
        return False
    signature = checkpoint_signature(frame)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    mismatches = {
        key: {"expected": value, "actual": state.get(key)}
        for key, value in signature.items()
        if state.get(key) != value
    }
    if mismatches or int(state.get("rows_done", -1)) != len(frame):
        raise RuntimeError(
            "Знайдено неузгоджений фінальний файл/checkpoint. "
            "Перевірте дані або запустіть із --restart."
        )
    embeddings = load_embeddings(expected_rows=len(frame))
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        raise RuntimeError("Фінальний файл із checkpoint не нормалізований.")
    write_embedding_manifest(frame)
    STATE_PATH.unlink(missing_ok=True)
    print("Відновлено завершення після атомарного збереження embeddings.npy.")
    print(f"Форма ембеддингів: {embeddings.shape}")
    return True


def audit_token_lengths(model, frame, batch_size: int = 256) -> dict[str, object]:
    """Measure real wordpiece truncation before the 512-token encoder limit."""

    lengths: list[int] = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        texts = [
            format_document_text(row.title, row.abstract)
            for row in batch.itertuples(index=False)
        ]
        encoded = model.tokenizer(
            texts,
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_length=True,
            verbose=False,
        )
        lengths.extend(int(length) for length in encoded["length"])
    maximum = max(lengths)
    worst_position = lengths.index(maximum)
    return {
        "over_limit": sum(length > 512 for length in lengths),
        "discarded_tokens": sum(max(0, length - 512) for length in lengths),
        "max_tokens": maximum,
        "worst_arxiv_id": str(frame.iloc[worst_position]["id"]),
    }


def prepare_output(frame, restart: bool):
    signature = checkpoint_signature(frame)
    if restart:
        PARTIAL_PATH.unlink(missing_ok=True)
        STATE_PATH.unlink(missing_ok=True)

    if PARTIAL_PATH.exists() or STATE_PATH.exists():
        if not PARTIAL_PATH.is_file() or not STATE_PATH.is_file():
            raise RuntimeError(
                "Checkpoint неповний. Запустіть скрипт із прапорцем --restart."
            )
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        mismatches = {
            key: {"expected": value, "actual": state.get(key)}
            for key, value in signature.items()
            if state.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                "Checkpoint належить іншій вибірці/моделі. "
                "Запустіть із --restart. Невідповідності: "
                + json.dumps(mismatches, ensure_ascii=False)
            )
        output = np.lib.format.open_memmap(PARTIAL_PATH, mode="r+")
        if output.shape != (len(frame), VECTOR_DIM):
            raise RuntimeError(
                f"Checkpoint має форму {output.shape}; запустіть із --restart."
            )
        rows_done = int(state.get("rows_done", 0))
        if not 0 <= rows_done <= len(frame):
            raise RuntimeError("Некоректний rows_done у checkpoint; використайте --restart.")
        print(f"Відновлюємо кодування з рядка {rows_done:,}.")
        return output, rows_done, signature

    PARTIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        PARTIAL_PATH,
        mode="w+",
        dtype=np.float32,
        shape=(len(frame), VECTOR_DIM),
    )
    write_state(signature, 0)
    return output, 0, signature


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size має бути додатним.")
    if args.cpu_threads <= 0:
        raise ValueError("cpu-threads має бути додатним.")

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
    if recover_finalized_checkpoint(frame, args.restart):
        return
    output, rows_done, signature = prepare_output(frame, args.restart)
    model = build_specter2_model(device=selected_device)
    print(
        f"Безпечний режим: device={model.device}, batch_size={args.batch_size}, "
        f"cpu_threads={args.cpu_threads}."
    )
    token_audit = audit_token_lengths(model, frame)
    print(
        "Token audit (limit=512): "
        f"over_limit={token_audit['over_limit']}, "
        f"discarded_tokens={token_audit['discarded_tokens']}, "
        f"max_tokens={token_audit['max_tokens']}, "
        f"worst_arxiv_id={token_audit['worst_arxiv_id']}"
    )

    progress = tqdm(
        initial=rows_done,
        total=len(frame),
        unit=" текст",
        desc="SPECTER2",
        mininterval=5.0,
    )
    try:
        for start in range(rows_done, len(frame), args.batch_size):
            end = min(start + args.batch_size, len(frame))
            batch = frame.iloc[start:end]
            texts = [
                format_document_text(row.title, row.abstract)
                for row in batch.itertuples(index=False)
            ]
            encoded = model.encode(
                texts,
                batch_size=args.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            encoded = np.asarray(encoded, dtype=np.float32)
            if encoded.shape != (end - start, VECTOR_DIM):
                raise ValueError(
                    f"Неочікувана форма батча {start}:{end}: {encoded.shape}."
                )
            if not np.isfinite(encoded).all():
                raise ValueError(
                    f"Модель повернула NaN/infinity у батчі {start}:{end}."
                )
            output[start:end] = encoded
            output.flush()
            write_state(signature, end)
            progress.update(end - start)
    finally:
        progress.close()

    embeddings = np.asarray(output)
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        raise ValueError(
            f"Нормалізація не пройшла перевірку: {norms.min():.6f}..{norms.max():.6f}."
        )

    del embeddings
    del output
    os.replace(PARTIAL_PATH, EMBEDDINGS_PATH)
    write_embedding_manifest(frame)
    STATE_PATH.unlink(missing_ok=True)

    print(f"Модель: {MODEL_NAME}")
    print("Pooling: CLS; normalize_embeddings=True")
    print(f"Пристрій: {model.device}")
    print(f"Оброблено текстів: {len(frame):,}")
    print(f"Форма ембеддингів: ({len(frame)}, {VECTOR_DIM})")
    print(f"Розмірність: {VECTOR_DIM}")
    print(f"Норма першого ембеддингу: {norms[0]:.6f}")
    print(f"Збережено в {EMBEDDINGS_PATH.relative_to(EMBEDDINGS_PATH.parents[1])}")


if __name__ == "__main__":
    main()
