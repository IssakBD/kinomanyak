"""Прогон набора queries.json через настоящую модель.

    uv run check.py                                # один прогон
    uv run check.py --runs 3 --backend local-only  # три прогона, только qwen
    uv run check.py --runs 3 --backend cloud       # три прогона, только облако

Каждый запрос идёт через тот же recommend, что и kino.py (локальная модель,
при недоступности облачная), каждый вызов пишется в calls.jsonl.
Печатает исходы, сколько чужих id и нарушений условий поймала проверка кода,
сколько запросов с ожиданием пройдено, время и цену одного запроса.
"""

import argparse
import contextlib
import io
import json
import os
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
    """Один прогон набора. Возвращает Counter итогов и строки журнала прогона."""
    stats = Counter()
    rows_all = []
    for n, item in enumerate(items, 1):
        query, expect = item["query"], item.get("expect")
        before = len(log_rows())
        with contextlib.redirect_stdout(io.StringIO()):  # фильмы печатает pick
            outcome, ids, model = kino.recommend(query, films, tries)
        rows = log_rows()[before:]
        rows_all += rows
        broken = [v["id"] for r in rows for v in r.get("violations") or []]
        stats["rejected"] += sum(len(r.get("rejected") or []) for r in rows)
        stats["violations"] += len(broken)
        stats["outcome:" + outcome] += 1
        stats["model:" + str(model)] += 1
        mark, note = "    ", ""
        if expect:
            stats["checked"] += 1
            good, note = passed(expect, outcome, ids)
            stats["passed"] += good
            mark = "ok  " if good else "FAIL"
        shown = ", ".join(titles[str(i)] for i in ids) or "—"
        if broken:
            note = (note + "; " if note else "") + "код убрал: " + ", ".join(
                titles[str(i)] for i in broken)
        print(f"{mark} {n:2}. {query[:48]:48} {outcome:9} {shown}"
              + (f"  ({note})" if note else ""))
    return stats, rows_all


def percent(part, whole):
    return f"{part / whole:.0%}" if whole else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1, help="сколько прогонов набора")
    parser.add_argument("--backend", choices=["local", "local-only", "cloud"],
                        help="какую модель спрашивать (по умолчанию KINO_BACKEND из .env)")
    args = parser.parse_args()
    load_dotenv(HERE / ".env")
    if args.backend:
        os.environ["KINO_BACKEND"] = args.backend
    tries = kino.backends()
    if not tries:
        print("Нет доступных моделей: проверьте .env (см. .env.example)")
        return 2
    films = kino.load_films()
    titles = {str(f["id"]): f["title"] for f in films}
    items = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))

    total, rows, per_run = Counter(), [], []
    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n=== Прогон {run} из {args.runs}")
        stats, run_rows = run_once(items, films, tries, titles)
        total += stats
        rows += run_rows
        per_run.append(f"{stats['passed']}/{stats['checked']}")

    requests = args.runs * len(items)
    usd = sum(r.get("usd") or 0 for r in rows)
    priced = any(isinstance(r.get("usd"), (int, float)) for r in rows)
    seconds = sum(r.get("seconds") or 0 for r in rows)
    tokens_in = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in rows)
    models = {k[6:]: v for k, v in total.items() if k.startswith("model:")}
    outcomes = {k[8:]: v for k, v in total.items() if k.startswith("outcome:")}

    print(f"\nМодель: {', '.join(f'{m} ({n})' for m, n in models.items())}")
    print(f"Исходы: {outcomes}")
    print(f"Чужих id поймано: {total['rejected']}")
    print(f"Нарушений условий поймано кодом: {total['violations']}")
    print(f"Пройдено: {total['passed']} из {total['checked']} запросов с ожиданием "
          f"({percent(total['passed'], total['checked'])})"
          + (f"; по прогонам: {', '.join(per_run)}" if args.runs > 1 else ""))
    print(f"Запросов: {requests}, вызовов модели: {len(rows)}; на запрос: "
          f"{seconds / requests:.1f} с, вход {tokens_in // requests} токенов, "
          + (f"${usd / requests:.4f}" if priced else "цена неизвестна"))
    print(f"Журнал: {kino.LOG_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
