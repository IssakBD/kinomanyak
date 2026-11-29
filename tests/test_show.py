"""Подсчёт итогов журнала в show.py: без модели."""

from show import summary


def test_summary_counts_tokens_price_and_rejected():
    rows = [
        {"outcome": "ok", "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
         "usd": 0.001, "seconds": 2.0},
        {"outcome": "invalid", "rejected": ["x-1", "x-2"],
         "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
         "usd": 0.002, "seconds": 4.0},
        {"outcome": "no_connection", "usage": None, "usd": None, "seconds": 0.1},
    ]
    s = summary(rows)
    assert s["calls"] == 3
    assert s["outcomes"] == {"ok": 1, "invalid": 1, "no_connection": 1}
    assert s["rejected"] == 2
    assert (s["prompt"], s["completion"], s["with_usage"]) == (2000, 150, 2)
    assert abs(s["usd"] - 0.003) < 1e-12
