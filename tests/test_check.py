"""Правило «запрос пройден» из check.py: без модели."""

from check import passed


def test_no_match_expected():
    assert passed({"no_match": True}, "no_match", [])[0]
    assert not passed({"no_match": True}, "ok", ["a-1"])[0]


def test_must_needs_at_least_one():
    assert passed({"must": ["a-1", "a-2"]}, "ok", ["a-3", "a-2"])[0]
    assert not passed({"must": ["a-1"]}, "ok", ["a-3"])[0]


def test_forbid_fails_if_shown():
    assert not passed({"must": ["a-1"], "forbid": ["a-9"]}, "ok", ["a-1", "a-9"])[0]
    assert passed({"forbid": ["a-9"]}, "ok", ["a-1"])[0]


def test_expectation_needs_ok_outcome():
    assert not passed({"must": ["a-1"]}, "invalid", [])[0]
    assert not passed({"forbid": ["a-9"]}, "no_match", [])[0]
