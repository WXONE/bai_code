"""Prepare and run controlled evaluation of the recognition grounded agent."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from agent import KnowledgeStore, OpenAICompatibleClient, build_evidence, build_messages


ROOT = Path(__file__).resolve().parents[1]


def image_content(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def direct_vlm_messages(path: Path, categories: list[str], scenario: str) -> list[dict[str, Any]]:
    instruction = {
        "task": "Inspect the image and identify its Bai furniture pattern category",
        "allowed_categories": categories,
        "scenario": scenario,
        "required_output": {
            "recognition": "one allowed category",
            "visual_explanation": "visible evidence",
            "cultural_interpretation": "cautious interpretation",
            "design_suggestions": ["two suggestions"],
            "uncertainty_note": "limitations",
            "citations": [],
        },
        "rule": "Return one valid JSON object and do not invent sources",
    }
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": json.dumps(instruction, ensure_ascii=False)},
                image_content(path),
            ],
        }
    ]


def select_balanced_positions(labels: np.ndarray, probabilities: np.ndarray, sample_size: int) -> list[int]:
    classes = sorted(set(int(item) for item in labels.tolist()))
    if sample_size < len(classes):
        raise ValueError("sample size must be at least the number of classes")
    base = sample_size // len(classes)
    remainder = sample_size % len(classes)
    chosen: list[int] = []
    for rank, class_id in enumerate(classes):
        positions = np.where(labels == class_id)[0]
        count = min(len(positions), base + (1 if rank < remainder else 0))
        ordered = sorted(
            positions.tolist(),
            key=lambda pos: float(np.sort(probabilities[pos])[-1] - np.sort(probabilities[pos])[-2]),
        )
        if count == 1:
            offsets = [len(ordered) // 2]
        else:
            offsets = np.linspace(0, len(ordered) - 1, count).round().astype(int).tolist()
        chosen.extend(ordered[offset] for offset in offsets)
    return chosen


def load_inputs(split_path: Path, prediction_path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    prediction = np.load(prediction_path)
    probabilities = np.asarray(prediction["probabilities"], dtype=np.float32)
    test_indices = np.asarray(split["test_idx"], dtype=np.int64)
    labels = np.asarray(split["labels"], dtype=np.int64)[test_indices]
    if len(probabilities) != len(test_indices):
        raise ValueError("prediction rows do not align with split test indices")
    return split, probabilities, test_indices, labels


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "models" / "split.json")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "models" / "fusion_experiments" / "cross_attention" / "test_predictions.npz",
    )
    parser.add_argument("--knowledge", type=Path, default=ROOT / "knowledge" / "bai_pattern_knowledge.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "agent_evaluation")
    parser.add_argument("--sample-size", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", default="museum interpretation and pattern inspired design")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-model", default="Qwen3-8B-Instruct")
    parser.add_argument("--vlm-model", default="Qwen3-VL-8B-Instruct")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-direct-recognition-all", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    split, probabilities, test_indices, labels = load_inputs(args.split, args.predictions)
    categories = list(split["categories"])
    paths = [Path(item) for item in split["paths"]]
    positions = select_balanced_positions(labels, probabilities, args.sample_size)
    store = KnowledgeStore.load(args.knowledge)
    api_key = os.getenv(args.api_key_env)
    llm_client = OpenAICompatibleClient(args.base_url, args.llm_model, api_key)
    vlm_client = OpenAICompatibleClient(args.base_url, args.vlm_model, api_key)

    rows: list[dict[str, Any]] = []
    conditions = ["direct_vlm", "category_only", "probability_evidence", "grounded_agent"]
    for position in positions:
        dataset_index = int(test_indices[position])
        path = paths[dataset_index]
        evidence = build_evidence(categories, probabilities[position].tolist())
        records = store.retrieve(evidence)
        for condition in conditions:
            if condition == "direct_vlm":
                messages = direct_vlm_messages(path, categories, args.scenario)
                client = vlm_client
            else:
                messages = build_messages(
                    evidence,
                    records if condition == "grounded_agent" else [],
                    scenario=args.scenario,
                    condition=condition,
                )
                client = llm_client
            response = None if args.dry_run else client.chat(messages)
            rows.append(
                {
                    "image_id": dataset_index,
                    "image_path": str(path),
                    "true_category": categories[int(labels[position])],
                    "condition": condition,
                    "recognition_evidence": evidence if condition != "direct_vlm" else None,
                    "retrieved_record_ids": [record["record_id"] for record in records]
                    if condition == "grounded_agent"
                    else [],
                    "messages": messages if args.dry_run else None,
                    "response": response,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "generation_records.jsonl", rows)

    if not args.dry_run:
        blinded = rows[:]
        random.shuffle(blinded)
        key_rows: list[dict[str, Any]] = []
        with (args.output_dir / "blind_evaluation.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            fieldnames = [
                "response_id",
                "image_id",
                "response",
                "visual_consistency",
                "cultural_cautiousness",
                "design_usefulness",
                "overall_quality",
                "supported_claim_count",
                "unsupported_claim_count",
                "reviewer_notes",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for response_id, row in enumerate(blinded, start=1):
                writer.writerow({"response_id": response_id, "image_id": row["image_id"], "response": row["response"]})
                key_rows.append({"response_id": response_id, "image_id": row["image_id"], "condition": row["condition"]})
        (args.output_dir / "condition_key.json").write_text(
            json.dumps(key_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.run_direct_recognition_all:
        recognition_rows: list[dict[str, Any]] = []
        for position, dataset_index in enumerate(test_indices.tolist()):
            path = paths[int(dataset_index)]
            messages = direct_vlm_messages(path, categories, "category recognition only")
            response = None if args.dry_run else vlm_client.chat(messages, max_tokens=500)
            recognition_rows.append(
                {
                    "image_id": int(dataset_index),
                    "image_path": str(path),
                    "true_category": categories[int(labels[position])],
                    "messages": messages if args.dry_run else None,
                    "response": response,
                }
            )
        write_jsonl(args.output_dir / "direct_vlm_recognition.jsonl", recognition_rows)


if __name__ == "__main__":
    main()
