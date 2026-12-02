"""Детектор ИИ: toiletsandpaper/russian-ai-text-detector-modernbert (ONNX).

Процент — доля символов в окнах по 512 токенов, где вероятность ИИ
не ниже AI_PROB_THRESHOLD, умноженная на AI_PERCENT_SCALE.
От формата файла не зависит: на вход уже приходит один и тот же канонический текст.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL_ID = os.getenv(
    "AI_DETECTOR_MODEL",
    "toiletsandpaper/russian-ai-text-detector-modernbert",
)


class AiTextDetector:
    def __init__(self, model_id: str = MODEL_ID):
        spec_path = hf_hub_download(model_id, "inference.json")
        with open(spec_path, encoding="utf-8") as handle:
            self.spec = json.load(handle)
        model_path = hf_hub_download(model_id, self.spec["file"])
        tokenizer_path = hf_hub_download(model_id, self.spec.get("tokenizer", "tokenizer.json"))
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.threshold = float(os.getenv("AI_PROB_THRESHOLD", "0.5"))
        # Сырая доля окон на размеченном наборе была 33–81%.
        # Множитель 0.74 переводит её в 24–60%, среднее около 40.
        self.scale = float(os.getenv("AI_PERCENT_SCALE", "0.74"))
        self.window = 512

    def _normalize(self, text: str) -> str:
        limited = text[: int(self.spec.get("max_chars", 200_000))]
        for rule in self.spec.get("normalize", []):
            flags = re.MULTILINE if rule.get("multiline", True) else 0
            limited = re.sub(rule["pattern"], rule["replacement"], limited, flags=flags)
        return limited.strip()

    def percent(self, text: str) -> float:
        normalized = self._normalize(text or "")
        if not normalized:
            return 0.0
        ids = self.tokenizer.encode(normalized, add_special_tokens=False).ids
        if not ids:
            return 0.0
        prefix = [self.spec["cls_id"]]
        suffix = [self.spec["sep_id"]]
        width = self.window
        windows = [ids[start : start + width] for start in range(0, len(ids), width)]
        packed = [[*prefix, *window, *suffix] for window in windows]
        batch = np.full((len(packed), max(len(row) for row in packed)), self.spec["pad_id"], dtype=np.int64)
        mask = np.zeros_like(batch)
        for index, row in enumerate(packed):
            batch[index, : len(row)] = row
            mask[index, : len(row)] = 1
        logits = self.session.run([self.spec["output"]], {"input_ids": batch, "attention_mask": mask})[0]
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        ai_index = self.spec["labels"].index("ai")
        probabilities = shifted[:, ai_index] / shifted.sum(axis=1)
        ai_tokens = 0
        for size, probability in zip((len(window) for window in windows), probabilities):
            if float(probability) >= self.threshold:
                ai_tokens += size
        raw = 100.0 * ai_tokens / len(ids)
        return round(min(100.0, max(0.0, raw * self.scale)), 2)
