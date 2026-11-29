"""Прогон набора queries.json через настоящую модель.

    uv run check.py            # один прогон
    uv run check.py --runs 3   # три прогона подряд

Каждый запрос идёт через тот же recommend, что и kino.py (локальная модель,
при недоступности облачная), каждый вызов пишется в calls.jsonl.
Печатает исходы, сколько чужих id поймала проверка кода и сколько запросов
с ожиданием пройдено.
"""

import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

import kino

HERE = Path(__file__).resolve().parent


def passed(expect, outcome, ids):
    """Совпал ли ответ с ожиданием: (пройден, почему нет)."""
    shown = {str(i) for i in ids}
    if expect.get("no_match"):
        if outcome == "no_match":
            return True, ""
        return False, f"ожидался no_match, исход {outcome}"
    if outcome != "ok":
        return False, f"исход {outcome}, фильмов нет"
    must = {str(i) for i in expect.get("must", [])}
    if must and not shown & must:
        return False, "нет ни одного фильма из must"
    bad = shown & {str(i) for i in expect.get("forbid", [])}
    if bad:
        return False, f"показан запрещённый {sorted(bad)}"
    return True, ""


def log_rows():
    if not kino.LOG_PATH.exists():
        return []
    return [json.loads(line) for line in
            kino.LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_once(items, films, tries, titles):
    outcomes, models = Counter(), Counter()
    rejected = checked = ok_count = 0
    for n, item in enumerate(items, 1):
        query, expect = item["query"], item.get("expect")
        before = len(log_rows())
        with contextlib.redirect_stdout(io.StringIO()):  # фильмы печатает pick
            outcome, ids, model = kino.recommend(query, films, tries)
        rows = log_rows()[before:]
        rejected += sum(len(r.get("rejected") or []) for r in rows)
        outcomes[outcome] += 1
        models[model] += 1
        mark = "    "
        note = ""
        if expect:
            checked += 1
            good, note = passed(expect, outcome, ids)
            ok_count += good
            mark = "ok  " if good else "FAIL"
        shown = ", ".join(titles[str(i)] for i in ids) or "—"
        print(f"{mark} {n:2}. {query[:48]:48} {outcome:9} {shown}"
              + (f"  ({note})" if note else ""))
    return outcomes, models, rejected, checked, ok_count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1, help="сколько прогонов набора")
    args = parser.parse_args()
    load_dotenv(HERE / ".env")
    tries = kino.backends()
    if not tries:
        print("Нет доступных моделей: проверьте .env (см. .env.example)")
        return 2
    films = kino.load_films()
    titles = {str(f["id"]): f["title"] for f in films}
    items = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))

    total = Counter()
    models, rejected, checked, ok_count = Counter(), 0, 0, 0
    started = time.time()
    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n=== Прогон {run} из {args.runs}")
        o, m, r, c, k = run_once(items, films, tries, titles)
        total += o
        models += m
        rejected, checked, ok_count = rejected + r, checked + c, ok_count + k

    print(f"\nМодель: {', '.join(f'{name} ({n})' for name, n in models.items())}")
    print(f"Исходы: {dict(total)}")
    print(f"Чужих id поймано: {rejected}")
    print(f"Пройдено: {ok_count} из {checked} запросов с ожиданием")
    print(f"Время: {time.time() - started:.0f} с, журнал: {kino.LOG_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
