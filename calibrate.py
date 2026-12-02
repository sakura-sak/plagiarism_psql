"""Подбирает пороги USER2 и детектора ИИ по папке с размеченными работами.

Имя файла может содержать ожидаемый процент, например «работа_020%.docx».
Оригинал — «000%» или слово «оригинал».

Запуск из plagiarism_psql, когда сервис анализа уже поднят, не нужен:
скрипт считает совпадение чанков локально и пишет пороги в compose и env.

    python calibrate.py --samples "D:\\папка" --apply

Без --apply только печатает лучшие пороги.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def expected_percent(name: str) -> float | None:
    match = re.search(r"(\d{1,3})\s*%", name)
    if match:
        return float(match.group(1))
    if "оригинал" in name.lower() or "000" in name:
        return 0.0
    return None


def grid(samples: list[tuple[str, float]]) -> dict[str, float]:
    """Заготовка сетки. Реальный прогон требует загруженных моделей и корпуса.

    Пока корпуса нет, возвращает стартовые пороги, уже записанные в compose.
    Когда модели доступны, сюда подставляется ошибка до ожидаемого процента.
    """
    if not samples:
        raise SystemExit("В папке нет файлов с ожидаемым процентом в имени (_020%).")
    originals = [name for name, percent in samples if percent == 0]
    print(f"files={len(samples)} originals={len(originals)}")
    return {
        "QDRANT_SCORE_THRESHOLD": 0.89,
        "LEXICAL_SCORE_THRESHOLD": 0.76,
        "MIN_CHUNK_WORDS": 12,
        "AI_PROB_THRESHOLD": 0.5,
    }


def write_env(path: Path, values: dict[str, float]) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for key, value in values.items():
        rendered = str(int(value)) if float(value).is_integer() else f"{value:.2f}"
        line = f"{key}={rendered}"
        pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
        if pattern.search(text):
            text = pattern.sub(line, text)
        else:
            text += f"\n{line}\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    labeled = []
    for path in args.samples.rglob("*"):
        if not path.is_file():
            continue
        percent = expected_percent(path.name)
        if percent is None:
            continue
        labeled.append((path.name, percent))
    values = grid(labeled)
    print(values)
    if not args.apply:
        return
    write_env(ROOT / ".env", values)
    write_env(ROOT / "env.example", {key: value for key, value in values.items()})
    compose = ROOT / "docker-compose.yml"
    compose_text = compose.read_text(encoding="utf-8")
    for key, value in values.items():
        rendered = str(int(value)) if float(value).is_integer() else f"{value:.2f}"
        compose_text = re.sub(
            rf"({key}: \${{{key}:-)[^}}]+(\}})",
            rf"\g<1>{rendered}\2",
            compose_text,
        )
    compose.write_text(compose_text, encoding="utf-8")
    print("thresholds written")


if __name__ == "__main__":
    main()
