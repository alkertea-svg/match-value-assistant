"""
/analyze command helpers — separate fetch functions for odds and tennis stats,
plus the prompt builder and system prompt for DeepSeek.
"""
import json
import logging
from datetime import datetime

import httpx

from tennis_stats import (
    _load_data,
    _find_canonical,
    _player_matches,
    _h2h,
    _surface_rates,
    _recent_form,
    SURFACE_RU,
)

logger = logging.getLogger(__name__)

ANALYZE_SYSTEM_PROMPT = """Ты — профессиональный аналитик ставок на теннис.

Тебе передан структурированный JSON с реальными данными о матче. Твоя задача — провести строгий анализ ТОЛЬКО на основе этих данных.

Правила:
- НЕ выдумывай факты, которых нет в JSON.
- Если каких-то данных не хватает — явно укажи это в анализе.
- Все вероятности и выводы должны быть обоснованы конкретными числами из JSON.
- Отвечай строго на русском языке.

Формат ответа (Markdown):

🎾 *[Игрок 1] vs [Игрок 2]*

---

📊 *Собранные данные*
[Перечисли кратко, какие данные есть и каких нет]

---

🎯 *Вероятность победы*
• [Игрок 1]: X%
• [Игрок 2]: X%
[Обоснование цифрами из JSON]

💰 *Value Bet*
[Конкретная ставка с обоснованием через коэффициенты из JSON. Если коэффициентов нет — укажи.]

⚠️ *Уровень риска*: Низкий / Средний / Высокий
[Обоснование]

📈 *Прогноз счёта по сетам*
[Прогноз с обоснованием из данных]

🏆 *Лучшие рынки для ставок*
• [рынок 1]
• [рынок 2]

📝 *Детальное объяснение*
[3–5 предложений строго по данным из JSON.]"""


async def fetch_odds_data(player1: str, player2: str, api_key: str) -> dict | None:
    """Fetch odds from The Odds API for an event matching both player names.
    Returns a compact dict or None if not found."""
    try:
        async with httpx.AsyncClient(timeout=15) as http:
            resp = await http.get(
                "https://api.the-odds-api.com/v4/sports/upcoming/odds/",
                params={
                    "apiKey": api_key,
                    "regions": "eu",
                    "markets": "h2h",
                    "oddsFormat": "decimal",
                },
            )
        if resp.status_code != 200:
            logger.warning("Odds API %s: %s", resp.status_code, resp.text[:200])
            return None

        p1 = player1.lower()
        p2 = player2.lower()

        for event in resp.json():
            home = event.get("home_team", "")
            away = event.get("away_team", "")
            if (p1 in home.lower() or p1 in away.lower()) and \
               (p2 in home.lower() or p2 in away.lower()):

                bookmakers = []
                for bk in event.get("bookmakers", []):
                    for market in bk.get("markets", []):
                        if market.get("key") != "h2h":
                            continue
                        odds = {o["name"]: o["price"] for o in market.get("outcomes", [])}
                        if odds.get(home) and odds.get(away):
                            entry = {
                                "bookmaker": bk.get("title", bk.get("key")),
                                home: odds[home],
                                away: odds[away],
                            }
                            if odds.get("Draw"):
                                entry["Draw"] = odds["Draw"]
                            bookmakers.append(entry)

                commence = event.get("commence_time", "")
                try:
                    dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
                    start_str = dt.strftime("%d.%m.%Y %H:%M UTC")
                except Exception:
                    start_str = commence

                def best(bks, key):
                    vals = [b[key] for b in bks if b.get(key)]
                    return max(vals) if vals else None

                bh = best(bookmakers, home)
                ba = best(bookmakers, away)

                return {
                    "sport": event.get("sport_title"),
                    "start_time": start_str,
                    "home_team": home,
                    "away_team": away,
                    "bookmakers_count": len(bookmakers),
                    "bookmakers": bookmakers[:6],
                    "best_odds": {
                        home: bh,
                        away: ba,
                        "implied_probability": {
                            home: round(1 / bh * 100, 1) if bh else None,
                            away: round(1 / ba * 100, 1) if ba else None,
                        },
                    },
                }

        return None

    except Exception as e:
        logger.error("fetch_odds_data error: %s", e)
        raise


async def fetch_stats_data(player1: str, player2: str) -> tuple[dict | None, list[str]]:
    """Load tennis CSV data and return (stats_dict, gaps_list)."""
    gaps = []

    rows = await _load_data()
    if not rows:
        gaps.append("База данных tennis-data.co.uk недоступна")
        return None, gaps

    name1 = _find_canonical(player1, rows)
    name2 = _find_canonical(player2, rows)

    if not name1:
        gaps.append(f"Игрок '{player1}' не найден в базе (2022–2025)")
    if not name2:
        gaps.append(f"Игрок '{player2}' не найден в базе (2022–2025)")
    if not name1 or not name2:
        return None, gaps

    matches1 = _player_matches(name1, rows)
    matches2 = _player_matches(name2, rows)
    rates1 = _surface_rates(name1, matches1)
    rates2 = _surface_rates(name2, matches2)
    h2h1, h2h2 = _h2h(name1, name2, rows)
    form1 = _recent_form(name1, matches1, 10)
    form2 = _recent_form(name2, matches2, 10)

    if h2h1 + h2h2 < 3:
        gaps.append(f"Мало H2H встреч в базе ({h2h1 + h2h2}), статистика менее показательна")

    def surface_dict(rates: dict) -> dict:
        out = {}
        for surf, (w, t) in rates.items():
            label = SURFACE_RU.get(surf, surf)
            out[label] = {"wins": w, "total": t, "win_pct": round(w / t * 100, 1) if t else 0}
        return out

    def recent_10(name: str, matches: list) -> list[dict]:
        result = []
        for m in matches[:10]:
            won = m.get("Winner", "").strip() == name
            date_raw = m.get("Date", "")
            for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
                try:
                    date_str = datetime.strptime(date_raw, fmt).strftime("%d.%m.%Y")
                    break
                except ValueError:
                    date_str = date_raw
            result.append({
                "result": "W" if won else "L",
                "opponent": (m.get("Loser") if won else m.get("Winner", "")).strip(),
                "surface": SURFACE_RU.get(m.get("Surface", "").strip(), m.get("Surface", "?")),
                "tournament": m.get("Tournament", "?").strip(),
                "date": date_str,
            })
        return result

    wins1 = sum(1 for m in matches1 if m.get("Winner", "").strip() == name1)
    wins2 = sum(1 for m in matches2 if m.get("Winner", "").strip() == name2)

    stats = {
        "source": "tennis-data.co.uk (2022–2025)",
        "player1": {
            "canonical_name": name1,
            "total_matches": len(matches1),
            "overall_win_pct": round(wins1 / len(matches1) * 100, 1) if matches1 else 0,
            "wins_last10": form1.count("✅"),
            "recent_form": form1,
            "surface_win_pct": surface_dict(rates1),
            "last_10_matches": recent_10(name1, matches1),
        },
        "player2": {
            "canonical_name": name2,
            "total_matches": len(matches2),
            "overall_win_pct": round(wins2 / len(matches2) * 100, 1) if matches2 else 0,
            "wins_last10": form2.count("✅"),
            "recent_form": form2,
            "surface_win_pct": surface_dict(rates2),
            "last_10_matches": recent_10(name2, matches2),
        },
        "head_to_head": {
            "player1_wins": h2h1,
            "player2_wins": h2h2,
            "total_meetings": h2h1 + h2h2,
        },
    }

    return stats, gaps


def build_prompt(payload: dict) -> str:
    json_str = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        f"Данные о матче (JSON):\n\n```json\n{json_str}\n```\n\n"
        f"Проведи детальный анализ строго по этим данным. "
        f"Все утверждения обосновывай конкретными числами из JSON."
    )
