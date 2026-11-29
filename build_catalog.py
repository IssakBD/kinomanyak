"""Сборка films.json из Wikidata.

    uv run build_catalog.py

Год, длительность, страны, языки и жанры берутся из Wikidata (SPARQL по IMDb id),
ответ сохраняется в data/wikidata_raw.json. Описания на русском лежат в
data/descriptions.json (пересказ сюжета моделью, это разрешено заданием).
Пять казахстанских фильмов из раздатки курса лежат в data/films_kz_example.json
со своими источниками и добавляются как есть.
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SPARQL = "https://query.wikidata.org/sparql"

# IMDb id → id в каталоге. Название в комментарии только для чтения кода,
# в каталог идёт русское название из Wikidata.
FILMS = [
    ("tt0816692", "Интерстеллар"), ("tt1375666", "Начало"),
    ("tt0133093", "Матрица"), ("tt0111161", "Побег из Шоушенка"),
    ("tt0109830", "Форрест Гамп"), ("tt0068646", "Крёстный отец"),
    ("tt0110912", "Криминальное чтиво"), ("tt0245429", "Унесённые призраками"),
    ("tt0096283", "Мой сосед Тоторо"), ("tt0114709", "История игрушек"),
    ("tt1049413", "Вверх"), ("tt2380307", "Тайна Коко"),
    ("tt2096673", "Головоломка"), ("tt0910970", "ВАЛЛ-И"),
    ("tt0110357", "Король Лев"), ("tt0088763", "Назад в будущее"),
    ("tt0078748", "Чужой"), ("tt0081505", "Сияние"),
    ("tt5052448", "Прочь"), ("tt6751668", "Паразиты"),
    ("tt0211915", "Амели"), ("tt1675434", "1+1"),
    ("tt3783958", "Ла-Ла Ленд"), ("tt0120338", "Титаник"),
    ("tt2278388", "Отель «Гранд Будапешт»"), ("tt1392190", "Безумный Макс"),
    ("tt1454468", "Гравитация"), ("tt3659388", "Марсианин"),
    ("tt2543164", "Прибытие"), ("tt0062622", "Космическая одиссея 2001"),
    ("tt0107048", "День сурка"), ("tt0099785", "Один дома"),
    ("tt0118767", "Брат"), ("tt0079579", "Москва слезам не верит"),
    ("tt0073179", "Ирония судьбы"), ("tt0070233", "Иван Васильевич"),
    ("tt0079944", "Сталкер"), ("tt2802154", "Левиафан"),
    ("tt0060196", "Хороший, плохой, злой"), ("tt1109624", "Паддингтон"),
    ("tt2582802", "Одержимость"), ("tt1285016", "Социальная сеть"),
    ("tt8946378", "Достать ножи"), ("tt1028532", "Хатико"),
    ("tt0167404", "Шестое чувство"),
    # Казахстан
    ("tt0374089", "Кочевник"), ("tt0416044", "Монгол"),
    ("tt0436854", "Тюльпан"), ("tt2090663", "Возвращение в «А»"),
    ("tt2522082", "В ожидании моря"), ("tt8305116", "Айка"),
    ("tt4564526", "Аманат"),
]

QUERY = """
SELECT ?imdb ?film ?title ?date ?minutes ?country ?language ?genre ?kind WHERE {
  VALUES ?imdb { %s }
  ?film wdt:P345 ?imdb; wdt:P31/wdt:P279* wd:Q11424.
  OPTIONAL { ?film rdfs:label ?title FILTER(lang(?title) = "ru") }
  OPTIONAL { ?film wdt:P577 ?date }
  OPTIONAL { ?film p:P2047/psv:P2047 [wikibase:quantityAmount ?minutes;
                                      wikibase:quantityUnit wd:Q7727] }
  OPTIONAL { ?film wdt:P495 ?c. ?c rdfs:label ?country FILTER(lang(?country) = "ru") }
  OPTIONAL { ?film wdt:P364 ?l. ?l rdfs:label ?language FILTER(lang(?language) = "ru") }
  OPTIONAL { ?film wdt:P136 ?g. ?g rdfs:label ?genre FILTER(lang(?genre) = "ru") }
  OPTIONAL { ?film wdt:P31 ?k. ?k rdfs:label ?kind FILTER(lang(?kind) = "ru") }
}
"""

COUNTRIES = {"Соединённые Штаты Америки": "США",
             "Соединённое Королевство": "Великобритания",
             "Республика Казахстан": "Казахстан"}

# Жанры Wikidata → короткие слова каталога. Жанр без записи здесь отбрасывается,
# build печатает такие жанры, чтобы таблицу можно было дополнить.
GENRES = {
    "драма": "драма", "драматический фильм": "драма", "фильм-драма": "драма",
    "комедийный фильм": "комедия", "кинокомедия": "комедия", "комедия": "комедия",
    "трагикомедия": "комедия", "романтическая комедия": "мелодрама",
    "комедийная драма": "драма", "чёрная комедия": "комедия",
    "фантастический фильм": "фантастика",
    "научно-фантастический фильм": "фантастика", "научная фантастика": "фантастика",
    "фэнтези": "фэнтези", "фэнтезийный фильм": "фэнтези",
    "фильм ужасов": "ужасы", "фильм-катастрофа": "триллер",
    "триллер": "триллер", "фильм-триллер": "триллер",
    "психологический триллер": "триллер", "детективный фильм": "детектив",
    "криминальный фильм": "криминал", "фильм о мафии": "криминал",
    "гангстерский фильм": "криминал", "неонуар": "криминал",
    "боевик": "боевик", "фильм-боевик": "боевик",
    "приключенческий фильм": "приключения", "приключения": "приключения",
    "мелодрама": "мелодрама", "романтический фильм": "мелодрама",
    "музыкальный фильм": "музыкальный", "мюзикл": "мюзикл",
    "анимационный фильм": "мультфильм", "мультфильм": "мультфильм",
    "полнометражный мультфильм": "мультфильм", "аниме": "мультфильм",
    "компьютерный анимационный фильм": "мультфильм",
    "семейный фильм": "семейный", "детский фильм": "семейный",
    "исторический фильм": "исторический", "военный фильм": "военный",
    "биографический фильм": "биография", "вестерн": "вестерн",
    "спагетти-вестерн": "вестерн", "спортивный фильм": "спорт",
    "космическая опера": "фантастика", "антиутопия": "фантастика",
    "постапокалиптика": "фантастика", "фильм о путешествиях во времени": "фантастика",
    "сатира": "комедия", "сатирический фильм": "комедия",
    "фильм-ограбление": "криминал", "мистика": "мистика",
    "антиутопический фильм": "фантастика", "твёрдая научная фантастика": "фантастика",
    "научно-фантастический экшн": "фантастика", "киберпанк": "фантастика",
    "постапокалиптический фильм": "фантастика", "фантастический фильм о космосе": "фантастика",
    "артхаусный научно-фантастический фильм": "фантастика",
    "юмористическая научная фантастика": "фантастика",
    "приключенческая фантастика": "фантастика",
    "фильм-тайна": "детектив", "экшен-триллер": "боевик", "нуар": "криминал",
    "историческая драма": "исторический", "исторический драматический фильм": "исторический",
    "криминальная драма": "криминал", "криминальный триллер": "криминал",
    "криминальная комедия": "комедия", "фильм-саспенс": "триллер",
    "психологический фильм-триллер": "триллер", "технотриллер": "триллер",
    "мистический фильм": "мистика", "фэнтезийная манга или аниме": "мультфильм",
    "психологический фильм ужасов": "ужасы", "фильм ужасов о сверхъестественном": "ужасы",
    "научно-фантастический фильм ужасов": "ужасы", "боди-хоррор": "ужасы",
    "фильм о монстрах": "ужасы", "комедия ужасов": "ужасы",
    "чёрный юмор": "комедия", "магический реализм": "фэнтези",
    "рождественский фильм": "семейный", "фильм-выживание": "приключения",
    "танцевальный фильм": "мюзикл", "процессуальная драма": "драма",
    "психологический драматический фильм": "драма",
    "фильм-охота за сокровищами": "приключения",
    "анимационный полнометражный фильм": "мультфильм",
    "полнометражный анимационный фильм": "мультфильм",
    "компьютерно-анимационный фильм": "мультфильм",
    "аниме-фильм": "мультфильм",
}

KINDS = {"анимационный фильм", "мультфильм", "анимационный полнометражный фильм",
         "полнометражный анимационный фильм", "компьютерный анимационный фильм",
         "компьютерно-анимационный фильм", "полнометражный мультфильм", "аниме",
         "аниме-фильм"}

LANGUAGES_SUFFIX = " язык"


def sparql(query):
    url = SPARQL + "?" + urllib.parse.urlencode({"query": query})
    request = urllib.request.Request(url, headers={
        "Accept": "application/sparql-results+json",
        "User-Agent": "kinomanyak-student-project/0.1"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return json.load(answer)


def fetch():
    values = " ".join(f'"{imdb}"' for imdb, _ in FILMS)
    raw = sparql(QUERY % values)
    DATA.mkdir(exist_ok=True)
    (DATA / "wikidata_raw.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    return raw


def language(name):
    name = name.removesuffix(LANGUAGES_SUFFIX)
    return name


def collect(raw):
    by_imdb = {}
    for row in raw["results"]["bindings"]:
        value = {k: v["value"] for k, v in row.items()}
        item = by_imdb.setdefault(value["imdb"], {
            "film": value["film"], "titles": set(), "years": set(),
            "minutes": set(), "countries": set(), "languages": set(),
            "genres_raw": set()})
        if "title" in value:
            item["titles"].add(value["title"])
        if "date" in value:
            item["years"].add(int(value["date"][:4]))
        if "minutes" in value:
            item["minutes"].add(round(float(value["minutes"])))
        if "country" in value:
            item["countries"].add(COUNTRIES.get(value["country"], value["country"]))
        if "language" in value:
            item["languages"].add(language(value["language"]))
        if "genre" in value:
            item["genres_raw"].add(value["genre"])
        # «анимационный фильм» в Wikidata часто записан типом (P31), а не жанром
        if value.get("kind") in KINDS:
            item["genres_raw"].add(value["kind"])
    return by_imdb


def build():
    raw = fetch()
    found = collect(raw)
    descriptions = json.loads((DATA / "descriptions.json").read_text(encoding="utf-8"))
    films, problems, unknown_genres = [], [], set()
    for n, (imdb, hint) in enumerate(FILMS, 1):
        item = found.get(imdb)
        if not item:
            problems.append(f"{imdb} ({hint}): нет в Wikidata")
            continue
        missing = [k for k in ("titles", "years", "minutes", "countries", "languages")
                   if not item[k]]
        if missing:
            problems.append(f"{imdb} ({hint}): нет {missing}")
            continue
        genres = []
        for g in sorted(item["genres_raw"]):
            if g in GENRES:
                if GENRES[g] not in genres:
                    genres.append(GENRES[g])
            else:
                unknown_genres.add(g)
        if imdb not in descriptions:
            problems.append(f"{imdb} ({hint}): нет описания")
            continue
        films.append({
            "id": f"f-{n:03d}",
            "title": sorted(item["titles"])[0],
            "year": min(item["years"]),
            "minutes": max(item["minutes"]),
            "genres": genres,
            "countries": sorted(item["countries"]),
            "languages": sorted(item["languages"]),
            "description": descriptions[imdb],
            "source": item["film"].replace("http://", "https://"),
            "imdb": f"https://www.imdb.com/title/{imdb}/",
        })
    films += json.loads((DATA / "films_kz_example.json").read_text(encoding="utf-8"))
    if unknown_genres:
        print("Жанры без соответствия (отброшены):", ", ".join(sorted(unknown_genres)))
    for p in problems:
        print("Проблема:", p)
    no_genre = [f["title"] for f in films if not f["genres"]]
    if no_genre:
        print("Без жанров:", ", ".join(no_genre))
    (HERE / "films.json").write_text(
        json.dumps(films, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    kz = sum("Казахстан" in f["countries"] for f in films)
    print(f"films.json: {len(films)} фильмов, казахстанских {kz}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(build())
