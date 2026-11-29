"""Опыт с памятью модели: год и длительность 10 фильмов БЕЗ каталога в промпте.

    uv run memory_test.py

Модель отвечает по памяти (по весам), код сравнивает ответы с films.json.
Число расхождений показывает, почему в kino.py модель выбирает только id,
а год и длительность печатаются из каталога. Журнал: memory_calls.jsonl
(отдельно от calls.jsonl, чтобы не смешивать с прогоном check.py).
"""

import json
import sys
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from pydantic import BaseModel

import kino

HERE = Path(__file__).resolve().parent
LOG = HERE / "memory_calls.jsonl"

# 5 известных мировых фильмов и 5 казахстанских
FILM_IDS = ["f-001", "f-024", "f-003", "f-033", "f-035",
            "kz-02", "f-048", "f-046", "kz-04", "f-052"]


class Facts(BaseModel):
    year: int
    minutes: int


def ask(client, model, film, options):
    question = (f"Фильм «{film['title']}» (страна: {', '.join(film['countries'])}). "
                "В каком году он вышел и сколько длится в минутах? "
                "Ответь по памяти: year и minutes.")
    started = time.time()
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model,
           "film_id": film["id"], "request": question}
    try:
        completion = client.chat.completions.parse(
            model=model, messages=[{"role": "user", "content": question}],
            response_format=Facts, **options)
        facts = completion.choices[0].message.parsed
        row["answer"] = facts.model_dump() if facts else None
        row["usage"] = kino.usage_of(completion)
    except (openai.OpenAIError, ValueError) as exc:
        facts, row["error"] = None, f"{type(exc).__name__}: {str(exc)[:150]}"
    row["seconds"] = round(time.time() - started, 2)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
    return facts


def main():
    load_dotenv(HERE / ".env")
    tries = kino.backends()
    if not tries:
        print("Нет доступных моделей: проверьте .env")
        return 2
    _, client, model, options = tries[0]
    options = {k: v for k, v in options.items() if v is not None}
    by_id = {f["id"]: f for f in kino.load_films()}

    print(f"Модель: {model}, без каталога\n")
    print(f"{'фильм':34} {'год: каталог / модель':22} {'минуты: каталог / модель'}")
    wrong_year = wrong_minutes = films_wrong = 0
    for film_id in FILM_IDS:
        film = by_id[film_id]
        facts = ask(client, model, film, options)
        if facts is None:
            print(f"{film['title'][:33]:34} нет ответа")
            wrong_year += 1
            wrong_minutes += 1
            films_wrong += 1
            continue
        dy, dm = facts.year - film["year"], facts.minutes - film["minutes"]
        wrong_year += dy != 0
        wrong_minutes += dm != 0
        films_wrong += dy != 0 or dm != 0
        year = f"{film['year']} / {facts.year}" + (f" ({dy:+})" if dy else " ✓")
        minutes = f"{film['minutes']} / {facts.minutes}" + (f" ({dm:+})" if dm else " ✓")
        print(f"{film['title'][:33]:34} {year:22} {minutes}")

    n = len(FILM_IDS)
    print(f"\nРасхождений: год {wrong_year} из {n}, длительность {wrong_minutes} из {n}; "
          f"фильмов хотя бы с одной ошибкой: {films_wrong} из {n}")
    print(f"Журнал: {LOG.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
