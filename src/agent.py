"""Recognition grounded agent for Bai furniture pattern interpretation."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE = ROOT / "knowledge" / "bai_pattern_knowledge.json"
DEFAULT_CHECKPOINT = ROOT / "models" / "fusion_experiments" / "cross_attention" / "best_model.pt"
DEFAULT_EMBEDDER = os.getenv("QWEN3_VL_EMBEDDING_PATH")
DEFAULT_EMBEDDER_REPO = os.getenv("QWEN3_VL_EMBEDDING_REPO")

CATEGORY_ALIASES = {
    "geometric": "geometric",
    "geometry": "geometric",
    "animal": "animal",
    "animals": "animal",
    "antique": "antique object",
    "antique object": "antique object",
    "object": "antique object",
    "plant": "plant",
    "plants": "plant",
    "chinese character": "Chinese character",
    "chinese characters": "Chinese character",
    "character": "Chinese character",
    "combined": "combined",
    "combination": "combined",
}


def canonical_category(value: str) -> str:
    key = " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())
    return CATEGORY_ALIASES.get(key, value.strip())


def build_evidence(
    categories: Iterable[str],
    probabilities: Iterable[float],
    top_k: int = 3,
    confidence_threshold: float = 0.70,
    margin_threshold: float = 0.20,
    low_confidence_threshold: float = 0.45,
) -> dict[str, Any]:
    names = [canonical_category(str(item)) for item in categories]
    values = [float(item) for item in probabilities]
    if not names or len(names) != len(values):
        raise ValueError("categories and probabilities must have the same nonzero length")
    if any(not math.isfinite(item) or item < 0 for item in values):
        raise ValueError("probabilities must be finite and nonnegative")
    total = sum(values)
    if total <= 0:
        raise ValueError("at least one probability must be positive")
    values = [item / total for item in values]
    order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
    ranked = [
        {"rank": rank + 1, "category": names[index], "probability": values[index]}
        for rank, index in enumerate(order[: max(1, min(top_k, len(order)))])
    ]
    confidence = ranked[0]["probability"]
    second = ranked[1]["probability"] if len(ranked) > 1 else 0.0
    margin = confidence - second
    if confidence >= confidence_threshold and margin >= margin_threshold:
        uncertainty = "low"
    elif confidence < low_confidence_threshold:
        uncertainty = "high"
    else:
        uncertainty = "medium"
    return {
        "primary_category": ranked[0]["category"],
        "ranked_categories": ranked,
        "confidence": confidence,
        "margin": margin,
        "uncertainty": uncertainty,
    }


class KnowledgeStore:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    @classmethod
    def load(cls, path: str | Path = DEFAULT_KNOWLEDGE) -> "KnowledgeStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = payload.get("records", [])
        if not records:
            raise ValueError("the knowledge store contains no records")
        required = {"record_id", "category", "supported_claims", "sources"}
        for record in records:
            missing = required.difference(record)
            if missing:
                raise ValueError(f"knowledge record is missing fields {sorted(missing)}")
        return cls(records)

    def retrieve(self, evidence: dict[str, Any], records_per_category: int = 2) -> list[dict[str, Any]]:
        uncertainty = evidence["uncertainty"]
        category_count = 1 if uncertainty == "low" else 2 if uncertainty == "medium" else 3
        ranked = evidence["ranked_categories"]
        selected = [canonical_category(item["category"]) for item in ranked[:category_count]]
        if canonical_category(evidence["primary_category"]) == "combined" and len(ranked) > 1:
            selected.append(canonical_category(ranked[1]["category"]))
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for category in dict.fromkeys(selected):
            matched = [
                record
                for record in self.records
                if canonical_category(record["category"]) == category
            ]
            for record in matched[:records_per_category]:
                if record["record_id"] not in seen:
                    result.append(record)
                    seen.add(record["record_id"])
        return result


def build_messages(
    evidence: dict[str, Any],
    records: list[dict[str, Any]],
    scenario: str = "museum interpretation and pattern inspired design",
    condition: str = "grounded_agent",
) -> list[dict[str, Any]]:
    if condition not in {"category_only", "probability_evidence", "grounded_agent"}:
        raise ValueError(f"unsupported condition {condition}")
    system = (
        "You are an evidence constrained assistant for Bai furniture pattern interpretation. "
        "Separate visual recognition from cultural interpretation. Never invent a historical origin, "
        "symbolic meaning, ethnic attribution, or source. Return one valid JSON object and no markdown."
    )
    if condition == "category_only":
        supplied = {"primary_category": evidence["primary_category"]}
        grounding = []
        rules = [
            "Treat the supplied category as model evidence rather than an unquestionable fact.",
            "Do not make category specific cultural claims because no source records are supplied.",
        ]
    elif condition == "probability_evidence":
        supplied = evidence
        grounding = []
        rules = [
            "Reflect the confidence and margin in the wording.",
            "Mention plausible alternatives when uncertainty is medium or high.",
            "Do not make category specific cultural claims because no source records are supplied.",
        ]
    else:
        supplied = evidence
        grounding = records
        rules = [
            "Use only supported_claims for factual cultural statements.",
            "Cite every sourced statement with its record_id in square brackets.",
            "Treat visual_cues and design_operations as suggestions rather than historical facts.",
            "When the records do not support a claim, state that the available evidence is insufficient.",
            "Reflect the confidence and margin in the wording.",
        ]
    schema = {
        "recognition": "category assessment and alternatives",
        "visual_explanation": "visible evidence associated with the assessment",
        "cultural_interpretation": "only source supported interpretation or an insufficiency statement",
        "design_suggestions": ["two restrained suggestions for the stated scenario"],
        "uncertainty_note": "confidence boundary and need for expert review",
        "citations": ["record identifiers actually used"],
    }
    user_payload = {
        "scenario": scenario,
        "recognition_evidence": supplied,
        "retrieved_records": grounding,
        "rules": rules,
        "required_output_schema": schema,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: int = 180) -> None:
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.2, max_tokens: int = 1200) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"language model request failed with HTTP {error.code} {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"language model request failed {error.reason}") from error
        return payload["choices"][0]["message"]["content"]


class FusionRecognizer:
    """Loads the trained fusion checkpoint and predicts one image."""

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        embedder_path: str | None = DEFAULT_EMBEDDER,
        embedder_repo: str | None = DEFAULT_EMBEDDER_REPO,
        device: str = "cuda",
        gpu: int = 0,
        grid_size: int = 8,
        max_pixels: int = 1_000_000,
    ) -> None:
        import torch

        from fusion_models import build_model

        self.torch = torch
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        if not embedder_path or not embedder_repo:
            raise ValueError(
                "embedder_path and embedder_repo are required for image inference"
            )
        self.embedder_path = embedder_path
        self.embedder_repo = embedder_repo
        self.gpu = gpu
        self.grid_size = grid_size
        self.max_pixels = max_pixels
        self.embedder = None
        payload = torch.load(checkpoint, map_location="cpu")
        self.categories = [canonical_category(item) for item in payload["categories"]]
        self.model_name = payload.get("model_name", "cross_attention")
        state = payload["state_dict"]
        if self.model_name == "deep_only":
            visual_dim = int(state["head.2.weight"].shape[1])
            handcrafted_dim = int(payload["hand_mean"].shape[-1])
            model_dim = int(payload.get("args", {}).get("model_dim", 256))
        else:
            visual_dim = int(state["visual_proj.weight"].shape[1])
            handcrafted_dim = int(state["handcrafted_proj.1.weight"].shape[1])
            model_dim = int(state["visual_proj.weight"].shape[0])
        args = payload.get("args", {})
        token_count = int(state.get("position", torch.empty(1, grid_size * grid_size, 1)).shape[1])
        self.model = build_model(
            self.model_name,
            visual_dim=visual_dim,
            handcrafted_dim=handcrafted_dim,
            num_classes=len(self.categories),
            model_dim=model_dim,
            heads=int(args.get("heads", 8)),
            dropout=float(args.get("dropout", 0.1)),
            token_count=token_count,
        ).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.hand_mean = payload["hand_mean"].to(self.device)
        self.hand_std = payload["hand_std"].to(self.device)

    def _load_embedder(self) -> Any:
        if self.embedder is None:
            if self.embedder_repo not in sys.path:
                sys.path.insert(0, self.embedder_repo)
            try:
                from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
            except ImportError:
                from scripts.qwen3_vl_embedding import Qwen3VLEmbedder

            self.embedder = Qwen3VLEmbedder(
                model_name_or_path=self.embedder_path,
                device_map=f"cuda:{self.gpu}",
                max_pixels=self.max_pixels,
            )
        return self.embedder

    def predict_probabilities(self, image_path: str | Path) -> list[float]:
        from PIL import Image

        from fusion_features import handcrafted_grid, visual_grid

        image = Image.open(image_path).convert("RGB")
        visual = visual_grid(self._load_embedder(), image, self.grid_size)
        handcrafted = handcrafted_grid(image, self.grid_size)
        visual_tensor = self.torch.from_numpy(visual).unsqueeze(0).to(self.device)
        hand_tensor = self.torch.from_numpy(handcrafted).unsqueeze(0).to(self.device)
        hand_tensor = (hand_tensor - self.hand_mean) / self.hand_std
        with self.torch.no_grad():
            logits = self.model(visual_tensor, hand_tensor)
            probabilities = self.torch.softmax(logits, dim=1)[0].cpu().tolist()
        return [float(item) for item in probabilities]


def load_prediction(path: str | Path) -> tuple[list[str], list[float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    categories = payload["categories"]
    probabilities = payload["probabilities"]
    if isinstance(probabilities, dict):
        categories = list(probabilities)
        probabilities = list(probabilities.values())
    return list(categories), [float(item) for item in probabilities]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--prediction-json", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--knowledge", type=Path, default=DEFAULT_KNOWLEDGE)
    parser.add_argument("--embedder-path", default=DEFAULT_EMBEDDER)
    parser.add_argument("--embedder-repo", default=DEFAULT_EMBEDDER_REPO)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--scenario", default="museum interpretation and pattern inspired design")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--llm-model", default="Qwen3-8B-Instruct")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.prediction_json:
        categories, probabilities = load_prediction(args.prediction_json)
    else:
        recognizer = FusionRecognizer(
            checkpoint=args.checkpoint,
            embedder_path=args.embedder_path,
            embedder_repo=args.embedder_repo,
            device=args.device,
            gpu=args.gpu,
        )
        categories = recognizer.categories
        probabilities = recognizer.predict_probabilities(args.image)
    evidence = build_evidence(categories, probabilities)
    store = KnowledgeStore.load(args.knowledge)
    records = store.retrieve(evidence)
    messages = build_messages(evidence, records, scenario=args.scenario)
    result: dict[str, Any] = {
        "evidence": evidence,
        "retrieved_record_ids": [record["record_id"] for record in records],
        "messages": messages,
    }
    if not args.dry_run:
        client = OpenAICompatibleClient(
            args.base_url,
            args.llm_model,
            os.getenv(args.api_key_env),
        )
        result["response"] = client.chat(messages)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
