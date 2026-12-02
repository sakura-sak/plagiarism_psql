"""Скачивает модели при сборке образа, чтобы контейнер стартовал без сети."""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForMaskedLM, AutoTokenizer

ENCODER = os.getenv("EMBEDDING_MODEL", "deepvk/USER2-base")
DETECTOR = os.getenv("AI_DETECTOR_MODEL", "toiletsandpaper/russian-ai-text-detector-modernbert")
LEXICAL = os.getenv("LEXICAL_MODEL", "deepvk/RuModernBERT-base")

print(f"Downloading encoder: {ENCODER}")
SentenceTransformer(ENCODER, device="cpu")

print(f"Downloading AI detector: {DETECTOR}")
snapshot_download(DETECTOR, allow_patterns=["inference.json", "model.onnx", "tokenizer.json", "model.onnx.data"])

print(f"Downloading lexical model: {LEXICAL}")
AutoTokenizer.from_pretrained(LEXICAL)
AutoModelForMaskedLM.from_pretrained(LEXICAL)

print("Model preload complete.")
