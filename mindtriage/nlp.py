import json
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


class NLPModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ExtractedFeatures:
    emotions: list[str]
    category: str | None
    narrative_depth: float
    trigger: str | None
    duration: str | None
    impact: str | None
    coping: str | None
    support: str | None
    passive_self_harm_signal: bool = False
    active_self_harm_signal: bool = False

    def as_dict(self) -> dict:
        return {
            "primary_emotions": self.emotions,
            "problem_category": self.category,
            "narrative_depth": self.narrative_depth,
            "trigger": self.trigger,
            "duration": self.duration,
            "impact": self.impact,
            "coping": self.coping,
            "support": self.support,
        }


class NeuralFeatureExtractor:
    """Runs trained transformer models for emotion, topic and BIO slot extraction."""

    slot_confidence_threshold = 0.85

    def __init__(self, model_root: Path):
        self.ready = True
        self.validated = True
        self.validation_status = "deduplicated-questionnaire-holdout"
        task_dirs = {task: model_root / task for task in ("emotion", "topic", "slots")}
        missing = [str(path) for path in task_dirs.values() if not path.exists()]
        if missing:
            raise NLPModelUnavailable(f"Missing trained NLP model(s): {', '.join(missing)}")
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoModelForTokenClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise NLPModelUnavailable("PyTorch and Transformers are required") from exc

        self.torch = torch
        required = {
            "emotion": AutoModelForSequenceClassification,
            "topic": AutoModelForSequenceClassification,
            "slots": AutoModelForTokenClassification,
        }
        self.models = {}
        for task, model_class in required.items():
            task_dir = task_dirs[task]
            metrics_path = task_dir / "metrics.json"
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if metrics.get("cross_split_exact_text_overlap") != 0:
                    self.validated = False
            except (OSError, ValueError):
                self.validated = False
            tokenizer = AutoTokenizer.from_pretrained(task_dir, use_fast=True)
            model = model_class.from_pretrained(task_dir)
            model.eval()
            labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
            self.models[task] = (tokenizer, model, labels)
        if not self.validated:
            self.validation_status = "legacy-metrics-retrain-required"

    def _sequence_prediction(self, task: str, text: str) -> list[str]:
        tokenizer, model, labels = self.models[task]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with self.torch.no_grad():
            logits = model(**inputs).logits.squeeze(0)
        if task == "topic":
            return [labels[int(self.torch.softmax(logits, dim=0).argmax().item())]]
        probabilities = self.torch.sigmoid(logits)
        selected = [
            label for label, probability in zip(labels, probabilities)
            if float(probability) >= 0.5
        ]
        return selected or [labels[int(probabilities.argmax().item())]]

    def _slot_spans(self, text: str) -> dict[str, str]:
        tokenizer, model, labels = self.models["slots"]
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping").squeeze(0).tolist()
        with self.torch.no_grad():
            probabilities = self.torch.softmax(model(**encoded).logits, dim=-1).squeeze(0)
        confidences, predicted_ids = probabilities.max(dim=-1)
        confidences = confidences.tolist()
        predicted_ids = predicted_ids.tolist()

        pieces: dict[str, list[list[float | int]]] = {}
        active_slot = None
        for predicted_id, confidence, (start, end) in zip(
            predicted_ids, confidences, offsets
        ):
            if start == end:
                continue
            label = labels[predicted_id]
            if label == "O" or confidence < self.slot_confidence_threshold:
                active_slot = None
                continue
            prefix, slot = label.split("-", 1)
            if prefix == "B" or slot != active_slot:
                pieces.setdefault(slot, []).append([start, end, confidence, 1])
            else:
                span = pieces[slot][-1]
                span[1] = end
                span[2] += confidence
                span[3] += 1
            active_slot = slot

        result = {}
        for slot, spans in pieces.items():
            candidates = []
            for start, end, confidence_sum, token_count in spans:
                value = text[int(start):int(end)].strip(" ,.;:|-")
                if len(value) <= 1 or not any(character.isalnum() for character in value):
                    continue
                candidates.append(
                    (int(token_count), float(confidence_sum) / int(token_count), len(value), value)
                )
            if candidates:
                result[slot] = max(candidates, key=lambda candidate: candidate[:3])[-1]
        return result

    def extract(self, text: str) -> ExtractedFeatures:
        emotions = self._sequence_prediction("emotion", text)
        topic = self._sequence_prediction("topic", text)[0]
        spans = self._slot_spans(text)
        return ExtractedFeatures(
            emotions=emotions,
            category=topic,
            narrative_depth=min(1.0, round(len(text.split()) / 50.0, 2)),
            trigger=spans.get("trigger"),
            duration=spans.get("duration"),
            impact=spans.get("impact"),
            coping=spans.get("coping"),
            support=spans.get("support"),
        )


class UnavailableFeatureExtractor:
    def __init__(self, reason: str):
        self.reason = reason
        self.ready = False
        self.validated = False
        self.validation_status = "unavailable"

    def extract(self, text: str) -> ExtractedFeatures:
        raise NLPModelUnavailable(self.reason)


def build_feature_extractor(settings: Settings):
    try:
        return NeuralFeatureExtractor(settings.local_nlp_model_dir)
    except Exception as exc:
        return UnavailableFeatureExtractor(str(exc))
