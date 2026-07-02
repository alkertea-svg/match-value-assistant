import csv
import io
import logging
from collections import defaultdict
from datetime import datetime

import httpx

logger = logging.getLogger(__name__)

BASE = "http://www.tennis-data.co.uk"

ATP_TOURNAMENTS = [
    "ausopen", "frenchopen", "wimbledon", "usopen",
    "dubai", "indian_wells", "miami", "monte_carlo",
    "madrid", "rome", "cincinnati", "shanghai",
    "paris", "vienna", "basel", "stockholm",
]

WTA_TOURNAMENTS = [
    "ausopen", "frenchopen", "wimbledon", "usopen",
    "indian_wells", "miami", "madrid", "rome",
    "cincinnati", "montreal", "beijing",
]

YEARS = [2022, 2023, 2024, 2025]

SURFACE_RU = {
    "Hard":   "Хард",
    "Clay":   "Грунт",
    "Grass":  "Трава",
    "Carpet": "Ковёр",
    "I. Hard":"Хард (в зале)",
}

_cache: list[dict] | None = None


async def _fetch_csv(url: str, tour: str) -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as http:
            resp = await http.get(url)
        if resp.status_code != 200:
            return []
        reader = csv.DictReader(io.StringIO(resp.text))
        rows = []
        for row in reader:
            if row.get("Winner", "").strip():
                row["_tour"] = tour
                rows.append(row)
        logger.info("Fetched %d rows from %s", len(rows), url)
        return rows
    except Exception as e:
        logger.error("Failed to fetch %s: %s", url, e)
        return []


async def _load_data() -> list[dict]:
    global _cache
    if _cache is not None:
        return _cache

    logger.info("Loading tennis data from tennis-data.co.uk ...")
    all_rows: list[dict] = []

    for year in YEARS:
        for t in ATP_TOURNAMENTS:
            url = f"{BASE}/{year}/{t}.csv"
            all_rows.extend(await _fetch_csv(url, "ATP"))
        for t in WTA_TOURNAMENTS:
            url = f"{BASE}/{year}w/{t}.csv"
            all_rows.extend(await _fetch_csv(url, "WTA"))

    _cache = all_rows
    logger.info("Total rows cached: %d", len(all_rows))
    return _cache


def _normalize(name: str) -> str:
    return name.strip().lower()


def _find_canonical(query: str, rows: list[dict]) -> str | None:
    q = _normalize(query)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for field in ("Winner", "Loser"):
            name = row.get(field, "").strip()
            if name and q in _normalize(name):
                counts[name] += 1
    if not counts:
        return None
    return max(counts, key=lambda n: counts[n])


def _parse_date(row: dict) -> datetime:
    raw = row.get("Date", "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return datetime(1970, 1, 1)


def _player_matches(name: str, rows: list[dict]) -> list[dict]:
    result = [
        r for r in rows
        if r.get("Winner", "").strip() == name or r.get("Loser", "").strip() == name
    ]
    result.sort(key=_parse_date, reverse=True)
    return result


def _surface_rates(name: str, matches: list[dict]) -> dict[str, tuple[int, int]]:
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in matches:
        surface = m.get("Surface", "").strip() or "Unknown"
        stats[surface][1] += 1
        if m.get("Winner", "").strip() == name:
            stats[surface][0] += 1
    return {s: (v[0], v[1]) for s, v in stats.items()}


def _h2h(name1: str, name2: str, rows: list[dict]) -> tuple[int, int]:
    w1 = w2 = 0
    for m in rows:
        winner = m.get("Winner", "").strip()
        loser = m.get("Loser", "").strip()
        if winner == name1 and loser == name2:
            w1 += 1
        elif winner == name2 and loser == name1:
            w2 += 1
    return w1, w2


def _recent_form(name: str, matches: list[dict], n: int = 10) -> list[str]:
    return [
        "✅" if m.get("Winner", "").strip() == name else "❌"
        for m in matches[:n]
    ]


def _probability_estimate(
    name1: str, name2: str,
    rates1: dict, rates2: dict,
    h2h1: int, h2h2: int,
) -> tuple[float, float]:
    def overall_rate(rates: dict) -> float:
        total_w = sum(v[0] for v in rates.values())
        total_t = sum(v[1] for v in rates.values())
        return total_w / total_t if total_t else 0.5

    r1 = overall_rate(rates1)
    r2 = overall_rate(rates2)
    base_sum = r1 + r2
    p1_base = r1 / base_sum if base_sum else 0.5
    p2_base = r2 / base_sum if base_sum else 0.5

    h_total = h2h1 + h2h2
    if h_total >= 3:
        p1 = 0.6 * p1_base + 0.4 * (h2h1 / h_total)
        p2 = 0.6 * p2_base + 0.4 * (h2h2 / h_total)
    else:
        p1, p2 = p1_base, p2_base

    total = p1 + p2
    return round(p1 / total * 100, 1), round(p2 / total * 100, 1)


def _surface_block(rates: dict) -> str:
    lines = []
    for surf in ("Hard", "Clay", "Grass", "I. Hard"):
        if surf in rates:
            w, t = rates[surf]
            pct = round(w / t * 100) if t else 0
            label = SURFACE_RU.get(surf, surf)
            lines.append(f"  {label}: {pct}% ({w}/{t})")
    return "\n".join(lines) if lines else "  Нет данных"


def _format_last_matches(name: str, matches: list[dict], n: int = 10) -> str:
    lines = []
    for m in matches[:n]:
        date = _parse_date(m).strftime("%d.%m.%Y")
        surf_raw = m.get("Surface", "").strip()
        surface = SURFACE_RU.get(surf_raw, surf_raw or "?")
        tourney = m.get("Tournament", "?").strip()
        won = m.get("Winner", "").strip() == name
        opponent = m.get("Loser" if won else "Winner", "?").strip()
        result = "✅" if won else "❌"
        lines.append(f"{result} vs {opponent} — {surface}, {tourney}, {date}")
    return "\n".join(lines) if lines else "Нет данных"


async def get_tennis_stats(query1: str, query2: str | None = None) -> str:
    rows = await _load_data()

    if not rows:
        return (
            "⚠️ Не удалось загрузить данные с tennis\\-data\\.co\\.uk\\. "
            "Проверьте подключение к сети\\."
        )

    name1 = _find_canonical(query1, rows)
    if not name1:
        return f"❌ Игрок *{query1}* не найден в базе данных (2022–2025)."

    matches1 = _player_matches(name1, rows)
    rates1 = _surface_rates(name1, matches1)
    form1 = _recent_form(name1, matches1)

    if query2:
        name2 = _find_canonical(query2, rows)
        if not name2:
            return f"❌ Игрок *{query2}* не найден в базе данных (2022–2025)."

        matches2 = _player_matches(name2, rows)
        rates2 = _surface_rates(name2, matches2)
        form2 = _recent_form(name2, matches2)
        h2h1, h2h2 = _h2h(name1, name2, rows)
        p1, p2 = _probability_estimate(name1, name2, rates1, rates2, h2h1, h2h2)

        h2h_note = ""
        if h2h1 + h2h2 < 3:
            h2h_note = " _(мало встреч, вероятность по общему винрейту)_"

        return (
            f"🎾 *Статистика: {name1} vs {name2}*\n"
            f"_Источник: tennis\\-data\\.co\\.uk, 2022–2025_\n\n"
            f"―――――――――――\n\n"
            f"🤝 *Личные встречи (H2H):*\n"
            f"  {name1}: {h2h1}\n"
            f"  {name2}: {h2h2}\n\n"
            f"📈 *Форма — последние {len(form1)} матчей ({name1}):*\n"
            f"  {' '.join(form1)}\n\n"
            f"📈 *Форма — последние {len(form2)} матчей ({name2}):*\n"
            f"  {' '.join(form2)}\n\n"
            f"―――――――――――\n\n"
            f"🏟 *% побед по покрытию — {name1}:*\n"
            f"{_surface_block(rates1)}\n\n"
            f"🏟 *% побед по покрытию — {name2}:*\n"
            f"{_surface_block(rates2)}\n\n"
            f"―――――――――――\n\n"
            f"🎯 *Базовая вероятность победы:*{h2h_note}\n"
            f"  {name1}: {p1}%\n"
            f"  {name2}: {p2}%\n\n"
            f"―――――――――――\n\n"
            f"📋 *Последние 10 матчей — {name1}:*\n{_format_last_matches(name1, matches1)}\n\n"
            f"📋 *Последние 10 матчей — {name2}:*\n{_format_last_matches(name2, matches2)}"
        )

    else:
        total = len(matches1)
        wins = sum(1 for m in matches1 if m.get("Winner", "").strip() == name1)
        return (
            f"🎾 *Статистика: {name1}*\n"
            f"_Источник: tennis\\-data\\.co\\.uk, 2022–2025_\n\n"
            f"―――――――――――\n\n"
            f"📊 *Общий результат:* {wins}W / {total - wins}L из {total} матчей\n\n"
            f"📈 *Форма — последние {len(form1)} матчей:*\n"
            f"  {' '.join(form1)}\n\n"
            f"🏟 *% побед по покрытию:*\n"
            f"{_surface_block(rates1)}\n\n"
            f"―――――――――――\n\n"
            f"📋 *Последние 10 матчей:*\n{_format_last_matches(name1, matches1)}"
        )
