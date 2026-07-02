import csv
import io
import logging
from collections import defaultdict
from datetime import datetime

import httpx

logger = logging.getLogger(__name__)

YEARS = [2022, 2023, 2024, 2025]

ATP_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_{year}.csv"
WTA_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_{year}.csv"

_cache: list[dict] | None = None

SURFACE_RU = {
    "Hard": "Хард",
    "Clay": "Грунт",
    "Grass": "Трава",
    "Carpet": "Ковёр",
}


async def _fetch_csv(url: str) -> list[dict]:
    async with httpx.AsyncClient(timeout=20) as http:
        resp = await http.get(url)
    if resp.status_code != 200:
        return []
    reader = csv.DictReader(io.StringIO(resp.text))
    return list(reader)


async def _load_data() -> list[dict]:
    global _cache
    if _cache is not None:
        return _cache

    logger.info("Loading tennis CSV data from Jeff Sackmann datasets...")
    all_rows: list[dict] = []
    for year in YEARS:
        for url_tpl in (ATP_URL, WTA_URL):
            url = url_tpl.format(year=year)
            rows = await _fetch_csv(url)
            for row in rows:
                row["_tour"] = "ATP" if "tennis_atp" in url else "WTA"
            all_rows.extend(rows)
            logger.info("Loaded %d rows from %s", len(rows), url)

    _cache = all_rows
    logger.info("Total tennis rows loaded: %d", len(all_rows))
    return _cache


def _normalize(name: str) -> str:
    return name.strip().lower()


def _find_canonical(query: str, rows: list[dict]) -> str | None:
    """Return the canonical player name matching the query (case-insensitive substring)."""
    q = _normalize(query)
    seen: dict[str, int] = defaultdict(int)
    for row in rows:
        for field in ("winner_name", "loser_name"):
            name = row.get(field, "").strip()
            if name and q in _normalize(name):
                seen[name] += 1
    if not seen:
        return None
    return max(seen, key=lambda n: seen[n])


def _parse_date(row: dict) -> datetime:
    try:
        return datetime.strptime(row.get("tourney_date", "19700101"), "%Y%m%d")
    except ValueError:
        return datetime(1970, 1, 1)


def _player_matches(name: str, rows: list[dict]) -> list[dict]:
    """All matches involving this player, sorted newest first."""
    result = [
        r for r in rows
        if r.get("winner_name", "").strip() == name or r.get("loser_name", "").strip() == name
    ]
    result.sort(key=_parse_date, reverse=True)
    return result


def _surface_rates(name: str, matches: list[dict]) -> dict[str, tuple[int, int]]:
    """Returns {surface: (wins, total)} for each surface."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m in matches:
        surface = m.get("surface", "").strip() or "Unknown"
        won = m.get("winner_name", "").strip() == name
        stats[surface][1] += 1
        if won:
            stats[surface][0] += 1
    return {s: (v[0], v[1]) for s, v in stats.items()}


def _h2h(name1: str, name2: str, matches: list[dict]) -> tuple[int, int]:
    """Returns (name1_wins, name2_wins) in head-to-head."""
    w1 = w2 = 0
    for m in matches:
        winner = m.get("winner_name", "").strip()
        loser = m.get("loser_name", "").strip()
        if winner == name1 and loser == name2:
            w1 += 1
        elif winner == name2 and loser == name1:
            w2 += 1
    return w1, w2


def _recent_form(name: str, matches: list[dict], n: int = 10) -> list[str]:
    recent = matches[:n]
    return ["✅" if m.get("winner_name", "").strip() == name else "❌" for m in recent]


def _probability_estimate(
    name1: str, name2: str,
    surface_rates1: dict, surface_rates2: dict,
    h2h1: int, h2h2: int,
    surface: str | None = None,
) -> tuple[float, float]:
    """Simple probability estimate weighted from surface win rate and H2H."""
    def win_rate(rates: dict, surf: str | None) -> float:
        if surf and surf in rates:
            w, t = rates[surf]
            return w / t if t else 0.5
        totals = list(rates.values())
        total_w = sum(x[0] for x in totals)
        total_t = sum(x[1] for x in totals)
        return total_w / total_t if total_t else 0.5

    r1 = win_rate(surface_rates1, surface)
    r2 = win_rate(surface_rates2, surface)

    base_sum = r1 + r2
    p1_base = r1 / base_sum if base_sum else 0.5
    p2_base = r2 / base_sum if base_sum else 0.5

    h2h_total = h2h1 + h2h2
    if h2h_total >= 3:
        p1_h2h = h2h1 / h2h_total
        p2_h2h = h2h2 / h2h_total
        p1 = 0.6 * p1_base + 0.4 * p1_h2h
        p2 = 0.6 * p2_base + 0.4 * p2_h2h
    else:
        p1, p2 = p1_base, p2_base

    total = p1 + p2
    return round(p1 / total * 100, 1), round(p2 / total * 100, 1)


def _format_last_matches(name: str, matches: list[dict], n: int = 10) -> str:
    recent = matches[:n]
    lines = []
    for m in recent:
        date = _parse_date(m).strftime("%d.%m.%Y")
        surface = SURFACE_RU.get(m.get("surface", "").strip(), m.get("surface", "?"))
        tourney = m.get("tourney_name", "?")
        won = m.get("winner_name", "").strip() == name
        opponent = m.get("loser_name", "").strip() if won else m.get("winner_name", "").strip()
        score = m.get("score", "").strip() or "—"
        result = "✅ Победа" if won else "❌ Поражение"
        lines.append(f"{result} vs {opponent} ({score}) — {surface}, {tourney}, {date}")
    return "\n".join(lines) if lines else "Нет данных"


async def get_tennis_stats(query1: str, query2: str | None = None) -> str:
    rows = await _load_data()

    if not rows:
        return "⚠️ Не удалось загрузить данные. Попробуйте позже."

    name1 = _find_canonical(query1, rows)
    if not name1:
        return f"❌ Игрок *{query1}* не найден в базе данных (2022–2025)."

    matches1 = _player_matches(name1, rows)
    surface_rates1 = _surface_rates(name1, matches1)
    form1 = _recent_form(name1, matches1)
    last10_1 = _format_last_matches(name1, matches1)

    if query2:
        name2 = _find_canonical(query2, rows)
        if not name2:
            return f"❌ Игрок *{query2}* не найден в базе данных (2022–2025)."

        matches2 = _player_matches(name2, rows)
        surface_rates2 = _surface_rates(name2, matches2)
        form2 = _recent_form(name2, matches2)
        last10_2 = _format_last_matches(name2, matches2)
        h2h1, h2h2 = _h2h(name1, name2, rows)
        p1, p2 = _probability_estimate(name1, name2, surface_rates1, surface_rates2, h2h1, h2h2)

        def surface_block(name: str, rates: dict) -> str:
            lines = []
            for surf in ("Hard", "Clay", "Grass"):
                if surf in rates:
                    w, t = rates[surf]
                    pct = round(w / t * 100) if t else 0
                    lines.append(f"  {SURFACE_RU[surf]}: {pct}% ({w}/{t})")
            return "\n".join(lines) if lines else "  Нет данных"

        return (
            f"🎾 *Статистика: {name1} vs {name2}*\n"
            f"_(данные Jeff Sackmann Tennis Abstract, 2022–2025)_\n\n"
            f"―――――――――――\n\n"
            f"🤝 *Личные встречи (H2H):*\n"
            f"  {name1}: {h2h1} {'победа' if h2h1 == 1 else 'побед'}\n"
            f"  {name2}: {h2h2} {'победа' if h2h2 == 1 else 'побед'}\n\n"
            f"―――――――――――\n\n"
            f"📈 *Форма — последние {len(form1)} матчей ({name1}):*\n"
            f"  {' '.join(form1)}\n\n"
            f"📈 *Форма — последние {len(form2)} матчей ({name2}):*\n"
            f"  {' '.join(form2)}\n\n"
            f"―――――――――――\n\n"
            f"🏟 *% побед по покрытию — {name1}:*\n"
            f"{surface_block(name1, surface_rates1)}\n\n"
            f"🏟 *% побед по покрытию — {name2}:*\n"
            f"{surface_block(name2, surface_rates2)}\n\n"
            f"―――――――――――\n\n"
            f"🎯 *Базовая вероятность победы:*\n"
            f"  {name1}: {p1}%\n"
            f"  {name2}: {p2}%\n\n"
            f"―――――――――――\n\n"
            f"📋 *Последние 10 матчей — {name1}:*\n{last10_1}\n\n"
            f"📋 *Последние 10 матчей — {name2}:*\n{last10_2}"
        )

    else:
        def surface_block(name: str, rates: dict) -> str:
            lines = []
            for surf in ("Hard", "Clay", "Grass"):
                if surf in rates:
                    w, t = rates[surf]
                    pct = round(w / t * 100) if t else 0
                    lines.append(f"  {SURFACE_RU[surf]}: {pct}% ({w}/{t})")
            return "\n".join(lines) if lines else "  Нет данных"

        return (
            f"🎾 *Статистика: {name1}*\n"
            f"_(данные Jeff Sackmann Tennis Abstract, 2022–2025)_\n\n"
            f"―――――――――――\n\n"
            f"📈 *Форма — последние {len(form1)} матчей:*\n"
            f"  {' '.join(form1)}\n\n"
            f"🏟 *% побед по покрытию:*\n"
            f"{surface_block(name1, surface_rates1)}\n\n"
            f"―――――――――――\n\n"
            f"📋 *Последние 10 матчей:*\n{last10_1}"
        )
