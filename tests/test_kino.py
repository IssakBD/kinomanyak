"""Тесты pick с заглушкой вместо клиента: без сети и без ключа."""

import json
from types import SimpleNamespace

import openai
import pytest

import kino

try:
    import httpx2 as httpx
except ImportError:
    import httpx

REQUEST = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")

FILMS = [
    {"id": "a-1", "title": "Первый", "year": 2001, "minutes": 90,
     "genres": ["комедия"], "countries": ["Казахстан"], "languages": ["казахский"],
     "description": "Описание первого.", "source": "https://example.org/1"},
    {"id": "a-2", "title": "Второй", "year": 2002, "minutes": 100,
     "genres": ["драма"], "countries": ["США"], "languages": ["английский"],
     "description": "Описание второго.", "source": "https://example.org/2"},
    {"id": "a-3", "title": "Третий", "year": 2003, "minutes": 110,
     "genres": ["ужасы"], "countries": ["Франция"], "languages": ["французский"],
     "description": "Описание третьего.", "source": "https://example.org/3"},
    {"id": "a-4", "title": "Четвёртый", "year": 2004, "minutes": 120,
     "genres": ["семейный"], "countries": ["Япония"], "languages": ["японский"],
     "description": "Описание четвёртого.", "source": "https://example.org/4"},
]
QUERY = "что-нибудь доброе, но не ужасы"
USAGE = SimpleNamespace(prompt_tokens=1000, completion_tokens=50, total_tokens=1050)


def answer(*ids, status="ok"):
    return kino.Choice(status=status, reason="проверка",
                       picks=[{"film_id": i, "why": f"потому что {i}"} for i in ids])


def is_choice(schema):
    return "picks" in schema.model_fields


class Stub:
    """Ведёт себя как client: client.chat.completions.parse(...).

    На схему Filters отвечает фильтрами (по умолчанию — без условий),
    на схему выбора — result. error и refusal действуют на оба вызова.
    """

    def __init__(self, result=None, error=None, refusal=None, filters=None):
        self.result, self.error, self.refusal = result, error, refusal
        self.filters = filters or {}
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        schema = kwargs["response_format"]
        parsed = self.result if is_choice(schema) else schema(**self.filters)
        message = SimpleNamespace(parsed=None if self.refusal else parsed,
                                  refusal=self.refusal)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=USAGE)

    def choice_calls(self):
        return [c for c in self.calls if is_choice(c["response_format"])]


@pytest.fixture(autouse=True)
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(kino, "LOG_PATH", path)
    return path


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_ok_prints_from_catalog(capsys, log_path):
    outcome, ids = kino.pick(Stub(answer("a-2", "a-1")), "m-1", QUERY, FILMS)
    assert (outcome, ids) == ("ok", ["a-2", "a-1"])
    out = capsys.readouterr().out
    assert "Второй (2002, 100 мин)" in out and "Описание второго." in out
    assert out.index("Второй") < out.index("Первый")
    row = rows(log_path)[-1]
    assert row["model"] == "m-1" and row["outcome"] == "ok"
    assert QUERY in str(row["request"])
    assert row["usage"]["prompt_tokens"] == 1000


def test_alien_id_is_invalid_and_logged(capsys, log_path):
    outcome, ids = kino.pick(Stub(answer("a-1", "f-999")), "m-1", QUERY, FILMS)
    assert (outcome, ids) == ("invalid", [])
    assert "Первый" not in capsys.readouterr().out
    assert rows(log_path)[-1]["rejected"] == ["f-999"]


def test_duplicate_shown_once(capsys):
    outcome, ids = kino.pick(Stub(answer("a-3", "a-3")), "m", QUERY, FILMS)
    assert (outcome, ids) == ("ok", ["a-3"])
    assert capsys.readouterr().out.count("Третий") == 1


def test_more_than_three_cut():
    outcome, ids = kino.pick(Stub(answer("a-1", "a-2", "a-3", "a-4")), "m", QUERY, FILMS)
    assert (outcome, ids) == ("ok", ["a-1", "a-2", "a-3"])


def test_no_match(capsys):
    outcome, ids = kino.pick(Stub(answer(status="no_match")), "m", QUERY, FILMS)
    assert (outcome, ids) == ("no_match", [])
    assert "нет подходящего" in capsys.readouterr().out


def test_ok_without_picks_is_no_match():
    assert kino.pick(Stub(answer()), "m", QUERY, FILMS) == ("no_match", [])


def test_refusal():
    assert kino.pick(Stub(refusal="Не могу."), "m", QUERY, FILMS) == ("refusal", [])


def test_length():
    error = openai.LengthFinishReasonError(completion=SimpleNamespace(usage=USAGE))
    assert kino.pick(Stub(error=error), "m", QUERY, FILMS) == ("length", [])


def test_no_connection():
    error = openai.APIConnectionError(request=REQUEST)
    assert kino.pick(Stub(error=error), "m", QUERY, FILMS) == ("no_connection", [])


def test_api_status_error():
    response = httpx.Response(503, request=REQUEST)
    error = openai.APIStatusError("Error code: 503", response=response, body=None)
    assert kino.pick(Stub(error=error), "m", QUERY, FILMS) == ("error_503", [])


def test_validation_error_is_invalid():
    try:
        kino.Choice.model_validate_json('{"status": "ok"')
    except Exception as exc:  # noqa: BLE001
        error = exc
    assert kino.pick(Stub(error=error), "m", QUERY, FILMS) == ("invalid", [])


def test_prompt_has_tags_and_given_catalog():
    stub = Stub(answer("a-1"))
    kino.pick(stub, "m", QUERY, FILMS)
    prompt = "\n".join(m["content"] for m in stub.choice_calls()[0]["messages"])
    assert f"<запрос>\n{QUERY}\n</запрос>" in prompt
    assert "<каталог>" in prompt and "</каталог>" in prompt
    for film in FILMS:
        assert json.dumps(film["title"], ensure_ascii=False) in prompt
    assert stub.choice_calls()[0]["response_format"] is kino.Choice


def test_fallback_to_cloud_when_local_down():
    local = Stub(error=openai.APIConnectionError(request=REQUEST))
    cloud = Stub(answer("a-4"))
    tries = [("локальная", local, "local-m",
              {"reasoning_effort": "none", "temperature": 0.0}),
             ("облачная", cloud, "cloud-m", {"reasoning_effort": None})]
    outcome, ids, model = kino.recommend(QUERY, FILMS, tries)
    assert (outcome, ids, model) == ("ok", ["a-4"], "cloud-m")
    assert local.calls[0]["reasoning_effort"] == "none"
    assert local.calls[0]["temperature"] == 0.0
    assert "reasoning_effort" not in cloud.calls[0]
    assert "temperature" not in cloud.calls[0]


def test_no_fallback_on_no_match():
    cloud = Stub(answer("a-4"))
    tries = [("локальная", Stub(answer(status="no_match")), "local-m", {}),
             ("облачная", cloud, "cloud-m", {})]
    assert kino.recommend(QUERY, FILMS, tries)[0] == "no_match"
    assert not cloud.calls


class NoSchemaStub(Stub):
    """Сервер без structured output: parse даёт 501, create отвечает текстом."""

    def __init__(self, content, finish="stop"):
        super().__init__()
        self.content, self.finish = content, finish
        self.chat.completions.create = self.create

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        response = httpx.Response(501, request=REQUEST)
        raise openai.APIStatusError("Error code: 501 - structured output is unavailable",
                                    response=response, body=None)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content, refusal=None)
        choice = SimpleNamespace(message=message, finish_reason=self.finish)
        return SimpleNamespace(choices=[choice], usage=USAGE)


def test_no_structured_output_falls_back_to_json_prompt(log_path):
    stub = NoSchemaStub("```json\n" + answer("a-2").model_dump_json() + "\n```")
    assert kino.pick(stub, "m", QUERY, FILMS) == ("ok", ["a-2"])
    # фильтры и выбор: по одному parse (501) и одному create без схемы
    assert sum("response_format" not in c for c in stub.calls) == 2
    assert rows(log_path)[-1]["mode"] == "json_in_prompt"


def test_json_prompt_alien_id_still_invalid(log_path):
    stub = NoSchemaStub(answer("zzz").model_dump_json())
    assert kino.pick(stub, "m", QUERY, FILMS) == ("invalid", [])
    assert rows(log_path)[-1]["rejected"] == ["zzz"]


def test_json_prompt_broken_json_is_invalid():
    assert kino.pick(NoSchemaStub('{"status": "ok"'), "m", QUERY, FILMS) == ("invalid", [])


def test_backends_read_temperature_from_env(monkeypatch):
    monkeypatch.setenv("KINO_BACKEND", "local")
    monkeypatch.setenv("LOCAL_TEMPERATURE", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    local, cloud = kino.backends()
    assert local[3]["temperature"] == 0.0
    assert "temperature" not in cloud[3]


# ---------- Rare: условия проверяет код ----------

def test_filters_cut_catalog_before_choice(log_path):
    stub = Stub(answer("a-1"), filters={"max_minutes": 95})
    assert kino.pick(stub, "m", QUERY, FILMS) == ("ok", ["a-1"])
    prompt = "\n".join(m["content"] for m in stub.choice_calls()[0]["messages"])
    assert '"Первый"' in prompt and '"Второй"' not in prompt  # 100 мин > 95
    steps = [r["step"] for r in rows(log_path)]
    assert steps == ["filters", "choice"]
    assert rows(log_path)[-1]["request"]["catalog_ids"] == ["a-1"]


def test_code_drops_film_that_breaks_filter(capsys, log_path):
    # модель выбрала фильм на 120 мин, хотя условие «до 100»
    stub = Stub(answer("a-4", "a-1"), filters={"max_minutes": 100})
    assert kino.pick(stub, "m", QUERY, FILMS) == ("ok", ["a-1"])
    assert "Четвёртый" not in capsys.readouterr().out
    assert rows(log_path)[-1]["violations"][0]["id"] == "a-4"


def test_only_breaking_film_gives_no_match():
    stub = Stub(answer("a-3"), filters={"exclude_genres": ["ужасы"]})
    assert kino.pick(stub, "m", QUERY, FILMS) == ("no_match", [])


def test_nothing_left_after_filters_skips_choice(capsys, log_path):
    stub = Stub(answer("a-1"), filters={"max_minutes": 60})
    assert kino.pick(stub, "m", QUERY, FILMS) == ("no_match", [])
    assert not stub.choice_calls()
    assert rows(log_path)[-1]["step"] == "choice"
    assert "до 60 мин" in capsys.readouterr().out


def test_filter_words_only_from_catalog():
    schema = kino.filters_schema(FILMS)
    assert schema(languages=["казахский"]).languages == ["казахский"]
    with pytest.raises(Exception):
        schema(languages=["kazakh"])
    with pytest.raises(Exception):
        schema(must_genres=["family"])


def test_violations_rules():
    f = kino.Filters(max_minutes=100, languages=["казахский"],
                     exclude_genres=["ужасы"], must_genres=["комедия", "драма"])
    assert kino.violations(FILMS[0], f) == []                 # 90 мин, каз., комедия
    assert kino.violations(FILMS[1], f) == ["язык не казахский"]
    assert len(kino.violations(FILMS[2], f)) == 4           # 110, фр., ужасы, нет жанра
