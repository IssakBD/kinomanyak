"""Итоги журнала calls.jsonl: исходы, токены, цена, время. Модель не вызывается.

    uv run show.py               # calls.jsonl рядом с проектом
    uv run show.py другой.jsonl
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import kino

HERE = Path(__file__).resolve().parent
COMPARE = "gpt-5-mini"  # с какой облачной ценой сравнивать бесплатную модель


def read(path):
    rows, broken = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken += 1
    return rows, broken


def summary(rows):
    """Сводка по группе строк журнала одной модели."""
    with_usage = [r["usage"] for r in rows if r.get("usage")]
    prompt = sum(u["prompt_tokens"] for u in with_usage)
    completion = sum(u["completion_tokens"] for u in with_usage)
    priced = [r["usd"] for r in rows if isinstance(r.get("usd"), (int, float))]
    seconds = [r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float))]
    return {
        "calls": len(rows),
        "outcomes": Counter(r.get("outcome") for r in rows),
        "rejected": sum(len(r.get("rejected") or []) for r in rows),
        "json_in_prompt": sum(r.get("mode") == "json_in_prompt" for r in rows),
        "with_usage": len(with_usage),
        "prompt": prompt,
        "completion": completion,
        "usd": sum(priced) if priced else None,
        "seconds": sum(seconds) / len(seconds) if seconds else None,
    }


def money(value):
    return "нет цены" if value is None else f"${value:.4f}"


def show(rows):
    by_model = defaultdict(list)
    for r in rows:
        by_model[r.get("model")].append(r)
    total_usd = 0.0
    for model, group in sorted(by_model.items(), key=lambda x: -len(x[1])):
        s = summary(group)
        n = s["with_usage"] or 1
        print(f"\n{model}: {s['calls']} вызовов")
        print(f"  исходы: {dict(s['outcomes'])}")
        print(f"  чужих id отклонено: {s['rejected']}")
        if s["json_in_prompt"]:
            print(f"  без structured output (схема в промпте): {s['json_in_prompt']}")
        print(f"  токены: вход {s['prompt']}, выход {s['completion']}; "
              f"на вызов в среднем вход {s['prompt'] // n}, выход {s['completion'] // n}")
        per_call = None if s["usd"] is None else s["usd"] / s["calls"]
        print(f"  цена: всего {money(s['usd'])}, за вызов {money(per_call)}")
        if s["usd"] == 0 and model != COMPARE and COMPARE in kino.PRICES:
            cost_in, cost_out = kino.PRICES[COMPARE]
            same = (s["prompt"] * cost_in + s["completion"] * cost_out) / 1_000_000
            print(f"  те же токены в {COMPARE}: {money(same)}, за вызов {money(same / n)}")
        if s["seconds"] is not None:
            print(f"  время: в среднем {s['seconds']:.1f} с на вызов")
        total_usd += s["usd"] or 0
    print(f"\nВсего: {len(rows)} вызовов, {money(total_usd)}")


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else kino.LOG_PATH
    if not path.exists():
        print(f"Нет журнала {path}: сначала uv run check.py")
        return 1
    rows, broken = read(path)
    print(f"Журнал {path.name}: {len(rows)} строк" + (f", битых {broken}" if broken else ""))
    show(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
