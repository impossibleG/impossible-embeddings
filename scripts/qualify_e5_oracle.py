#!/usr/bin/env python3
"""Generate deterministic multilingual E5 Small qualification evidence from local pinned files.

This script is intentionally offline-only. Download and hash-check the artifacts named in the
curated manifest before running it, then pass the directory containing ``config.json``,
``model.safetensors``, ``model.onnx``, and the tokenizer files. It never executes model repository
code. The PyTorch oracle reads only ``model.safetensors``; ``model.onnx`` is hashed so the evidence
binds the exact ONNX artifact the server installs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import transformers
from transformers import AutoModel, AutoTokenizer


MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
QUERY_PREFIX = "query: "
DOCUMENT_PREFIX = "passage: "
EXPECTED_VERSIONS = {"torch": "2.8.0", "transformers": "4.56.1"}
CASES = (
    ("document_public", "document", "The weather is lovely today."),
    ("document_portuguese", "document", "O tempo está ótimo hoje."),
    ("document_polish", "document", "Dzisiaj jest piękna pogoda."),
    ("document_japanese", "document", "今日はとても良い天気です。"),
    ("document_unicode", "document", "Olá, 世界 — naïve café 🚀"),
    ("query_public", "query", "What is the capital of France?"),
    ("query_spanish", "query", "¿Cuál es la capital de Francia?"),
    ("document_empty", "document", ""),
)
BOUNDARY_TOKEN = "world"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepared_text(task: str, text: str) -> str:
    return f"{QUERY_PREFIX if task == 'query' else DOCUMENT_PREFIX}{text}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch_version = torch.__version__.split("+")[0]
    versions = {"torch": torch_version, "transformers": transformers.__version__}
    if versions != EXPECTED_VERSIONS:
        raise RuntimeError(f"qualification requires exact software versions {EXPECTED_VERSIONS}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    model = AutoModel.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.eval()
    torch.set_grad_enabled(False)

    def encode(texts: list[str]) -> tuple[list[list[int]], list[list[float]]]:
        inputs = tokenizer(
            texts,
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        token_ids = [
            row[: int(row_mask.sum().item())].tolist()
            for row, row_mask in zip(inputs["input_ids"], inputs["attention_mask"], strict=True)
        ]
        return token_ids, normalized.tolist()

    prepared = [prepared_text(task, text) for _, task, text in CASES]
    token_ids, batch_vectors = encode(prepared)
    evidence_cases: list[dict[str, Any]] = []
    for (name, task, text), ids, batch_vector, ready in zip(
        CASES, token_ids, batch_vectors, prepared, strict=True
    ):
        single_ids, single_vectors = encode([ready])
        max_delta = max(abs(left - right) for left, right in zip(batch_vector, single_vectors[0]))
        if ids != single_ids[0] or max_delta > 1e-6:
            raise RuntimeError(f"batch/single mismatch for {name}: {max_delta}")
        evidence_cases.append(
            {
                "name": name,
                "task": task,
                "text": text,
                "token_ids": ids,
                "embedding": [round(value, 9) for value in batch_vector],
            }
        )

    # "passage:" costs two tokens, so 508 single-token words plus <s> and </s> fill the window.
    exact_limit_text = " ".join([BOUNDARY_TOKEN] * 508)
    over_limit_text = f"{exact_limit_text} {BOUNDARY_TOKEN}"
    exact_ids = tokenizer(prepared_text("document", exact_limit_text), truncation=False)["input_ids"]
    over_ids = tokenizer(prepared_text("document", over_limit_text), truncation=False)["input_ids"]
    if len(exact_ids) != 512 or len(over_ids) != 513:
        raise RuntimeError("the public 512-token boundary fixture changed")

    artifacts = {}
    for name in (
        "config.json",
        "model.onnx",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        path = args.model_dir / name
        artifacts[name] = {"size": path.stat().st_size, "sha256": file_sha256(path)}

    evidence = {
        "schema_version": 1,
        "model": MODEL,
        "revision": REVISION,
        "oracle": {
            "implementation": "transformers.AutoModel/BertModel attention-masked mean pooling and L2 normalization",
            "remote_code": False,
            "offline": True,
            "software": versions,
        },
        "artifacts": artifacts,
        "cases": evidence_cases,
        "limits": {
            "max_tokens_including_special_tokens": 512,
            "exact_fixture": {
                "token": BOUNDARY_TOKEN,
                "repetitions": 508,
                "prefix": DOCUMENT_PREFIX,
                "token_count": 512,
            },
            "over_fixture": {
                "token": BOUNDARY_TOKEN,
                "repetitions": 509,
                "prefix": DOCUMENT_PREFIX,
                "token_count": 513,
            },
        },
    }
    args.output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
