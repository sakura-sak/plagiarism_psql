"""Справочная естественность лексики по deepvk/RuModernBERT-base.

Это не процент заимствований. Чем предсказуемее слова в тексте для
русской модели, тем выше оценка. На сравнение работ не влияет.
"""

from __future__ import annotations

import math
import os
import re

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL_ID = os.getenv("LEXICAL_MODEL", "deepvk/RuModernBERT-base")


class LexicalNaturalness:
    def __init__(self, model_id: str = MODEL_ID):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForMaskedLM.from_pretrained(model_id)
        self.model.eval()
        self.samples = max(1, int(os.getenv("LEXICAL_NATURALNESS_SAMPLES", "8")))

    def score(self, text: str) -> float | None:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text or "") if len(part.strip()) >= 40]
        if not sentences:
            return None
        step = max(1, len(sentences) // self.samples)
        chosen = sentences[::step][: self.samples]
        losses = []
        for sentence in chosen:
            encoded = self.tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
            input_ids = encoded["input_ids"]
            if input_ids.shape[1] < 6:
                continue
            # Маскируем каждое 4-е слово, чтобы не считать все позиции.
            masked = input_ids.clone()
            positions = list(range(1, input_ids.shape[1] - 1, 4))
            if not positions:
                continue
            masked[0, positions] = self.tokenizer.mask_token_id
            with torch.no_grad():
                logits = self.model(**{**encoded, "input_ids": masked}).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            total = 0.0
            for position in positions:
                target = int(input_ids[0, position])
                total += float(log_probs[0, position, target])
            losses.append(-total / len(positions))
        if not losses:
            return None
        mean_nll = sum(losses) / len(losses)
        # 0 — текст для модели очень странный, 100 — очень ожидаемый.
        natural = 100.0 / (1.0 + math.exp((mean_nll - 4.0) / 1.5))
        return round(natural, 2)
