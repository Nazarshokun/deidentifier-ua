"""Optional on-device name detector: a fine-tuned GLiNER model.

Enabled with DETECTORS=...,ner and NER_MODEL_PATH (a folder saved by
tools/audit/finetune_gliner.py). It complements the rules — it is trained on
the rules' output plus synthetic OCR-damaged names, so it generalizes to name
shapes no rule describes. Runs in-process; nothing leaves the computer.

`gliner` (and PyTorch) are optional dependencies, imported only when enabled.
"""

import asyncio
import functools

from ..core.config import Settings
from ..schemas.entities import EntitySpan, EntityType
from .detector_base import DetectionOutcome, DetectorError

_LABELS = ["person"]
_MAX_WORDS = 180


@functools.cache
def _load(path: str):
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise DetectorError(
            "Detector 'ner' is enabled but the gliner package is not installed; "
            "the document was NOT anonymized.",
            status_code=503,
        ) from exc
    return GLiNER.from_pretrained(path, local_files_only=True)


def _windows(text: str):
    """Line-aligned windows of at most ~_MAX_WORDS words, with offsets."""
    start = position = words = 0
    for line in text.split("\n"):
        count = len(line.split())
        if words + count > _MAX_WORDS and position > start:
            yield start, position
            start, words = position, 0
        words += count
        position += len(line) + 1
    yield start, len(text)


class NERDetector:
    name = "ner"
    version = "1.0"

    def __init__(self, settings: Settings):
        if not settings.NER_MODEL_PATH:
            raise DetectorError(
                "Detector 'ner' is enabled but NER_MODEL_PATH is not set; "
                "the document was NOT anonymized.",
                status_code=503,
            )
        self._path = settings.NER_MODEL_PATH
        self._threshold = settings.NER_THRESHOLD

    async def detect(self, text: str) -> DetectionOutcome:
        return await asyncio.to_thread(self._detect, text)

    def _detect(self, text: str) -> DetectionOutcome:
        model = _load(self._path)
        spans: list[EntitySpan] = []
        for start, end in _windows(text):
            chunk = text[start:end]
            if not chunk.strip():
                continue
            for found in model.predict_entities(chunk, _LABELS, threshold=self._threshold):
                a, b = start + found["start"], start + found["end"]
                if b <= a or not text[a:b].strip():
                    continue
                spans.append(
                    EntitySpan(
                        start=a,
                        end=b,
                        text=text[a:b],
                        entity_type=EntityType.PERSON_NAME,
                        confidence=round(float(found["score"]), 3),
                        detector=self.name,
                        metadata={"model": "gliner"},
                    )
                )
        return DetectionOutcome(spans=spans)
