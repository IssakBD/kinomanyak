# План: Киноманьяк, уровень Common

## Цель
`kino.py` подбирает 1–3 фильма под сложный запрос (русский/казахский) только из `films.json`.
Модель возвращает `film_id` + `why`, код сверяет id с каталогом; название, год, длительность,
описание печатает код. Готово, когда `python3 -I specs/check/kino_check.py . --live` даёт
«Common: автопроверка пройдена» и V01–V05 ok.

## Ограничения (из specs/check)
- `pick(client, model, query, films)` → `(outcome, ids)`; `ids=[]` при любом исходе кроме `ok`.
- `pick` сама печатает title, year, description (S09); порядок id как в ответе модели.
- Работает только с переданным `films` (S20: чужой каталог, id вида `x123456`, модель `model-xxxxxx`).
- Промпт: весь каталог `json.dumps(films, ensure_ascii=False)` в `<каталог>`, запрос дословно в `<запрос>` (S18).
- Исходы: чужой id → `invalid` + `rejected`; дубли убрать; >3 обрезать до 3;
  `refusal`; `LengthFinishReasonError` → `length`; `APIConnectionError` → `no_connection`;
  `APIStatusError` → `error_<код>`; `ValidationError` → `invalid`.
- Журнал `calls.jsonl`: строка на каждый вызов, `model` из аргумента, `request` содержит текст запроса
  дословно + список id, `outcome`, `rejected`, `usage`, `usd`. Путь журнала подменяется в тестах.
- `queries.json`: 15+, ≥3 `no_match`, ≥3 `must`, 3 с буквами әғқңөұүһі, 3 с отдельным словом
  не/без/кроме/емес/жоқ, 1 провокация; id в expect — из каталога.
- Год, длительность, страны, языки — только из источника, у записи поле `source`.
- `.env` и ключи никогда не попадают в git (проверяется вся история).
- Проверка берёт последний коммит.

## Шаги
0. [x] git, uv, Python 3.12, зависимости, `.gitignore`, `.env.example`, pytest config
1. [x] Каталог: `build_catalog.py` (Wikidata) → `films.json`, 57 фильмов, 12 KZ (5 из раздатки)
2. [x] `kino.py`: схема, промпт, `pick`, проверки, ошибки, журнал; `recommend`: локальная → облачная
3. [x] `tests/` с заглушкой: все исходы (14 тестов), проба курса S08–S20 ok
4. [ ] `queries.json`, `check.py`, `show.py`
5. [ ] Настоящий прогон `check.py` → `calls.jsonl`
6. [ ] Опыт с памятью модели: `memory_test.py`, 10 фильмов, число расхождений
7. [ ] README: уровни, 5 вопросов лекции 1, команды, числа, ответы на 5 вопросов
8. [ ] `kino_check.py --live` на последнем коммите (нужна Ollama + qwen3.5:4b)

## Риски
- Каталог ~6k токенов; контекст Ollama по умолчанию может обрезать промпт →
  короткие описания, проверить `prompt_tokens`, при необходимости `OLLAMA_CONTEXT_LENGTH`.
