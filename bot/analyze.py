"""
/analyze command — combines Odds API + tennis_stats data into a structured
JSON payload, then asks DeepSeek to produce a data-driven match analysis.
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
[Конкретная ставка с обоснованием через коэффициенты букмекеров из JSON. Если коэффициентов нет — укажи.]

⚠️ *Уровень риска*: Низкий / Средний / Высокий
[Обоснование]

📈 *Прогноз счёта по сетам*
[Прогноз с обоснованием из данных]

🏆 *Лучшие рынки для ставок*
• [рынок 1]
• [рынок 2]
• [рынок 3]

📝 *Детальное объяснение*
[3–5 предложений строго по данным из JSON. Укажи, если данных недостаточно для уверенного прогноза.]"""


async def _fetch_odds_for_players(player1: str, player2: str, api_key: str) -> dict | None:
    """Search The Odds API for an upcoming event involving both players."""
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
            logger.warning("Odds API returned %s: %s", resp.status_code, resp.text[:200])
            return None

        events = resp.json()
        p1 = player1.lower()
        p2 = player2.lower()

        for event in events:
            home = event.get("home_team", "").lower()
            away = event.get("away_team", "").lower()
            if (p1 in home or p1 in away) and (p2 in home or p2 in away):
                return event

        return None
    except Exception as e:
        logger.error("Odds API fetch error: %s", e)
        return None


def _extract_bookmaker_odds(event: dict, home: str, away: str) -> list[dict]:
    """Extract all bookmakers with h2h odds from the event."""
    result = []
    for bk in event.get("bookmakers", []):
        for market in bk.get("markets", []):
            if market.get("key") != "h2h":
                continue
            odds = {o["name"]: o["price"] for o in market.get("outcomes", [])}
            entry = {
                "bookmaker": bk.get("title", bk.get("key")),
                home: odds.get(home),
                away: odds.get(away),
            }
            draw = odds.get("Draw")
            if draw:
                entry["Draw"] = draw
            if odds.get(home) and odds.get(away):
                result.append(entry)
    return result


def _implied_probability(odds: float) -> float:
    return round(1 / odds * 100, 1) if odds else 0.0


def _best_odds(bookmakers: list[dict], player: str) -> float | None:
    prices = [b[player] for b in bookmakers if b.get(player)]
    return max(prices) if prices else None


async def collect_match_data(
    query1: str,
    query2: str,
    odds_api_key: str,
) -> dict:
    """
    Gather all available data for the match and return a structured dict.
    Missing data sections are set to None with an explanation string.
    """
    data: dict = {
        "players": {"player1": query1, "player2": query2},
        "odds": None,
        "tennis_stats": None,
        "data_gaps": [],
    }

    # ── 1. Odds API ──────────────────────────────────────────────────────────
    odds_event = await _fetch_odds_for_players(query1, query2, odds_api_key)

    if odds_event:
        home = odds_event["home_team"]
        away = odds_event["away_team"]
        bookmakers = _extract_bookmaker_odds(odds_event, home, away)
        best_home = _best_odds(bookmakers, home)
        best_away = _best_odds(bookmakers, away)

        commence = odds_event.get("commence_time", "")
        try:
            dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
            start_str = dt.strftime("%d.%m.%Y %H:%M UTC")
        except Exception:
            start_str = commence

        data["odds"] = {
            "sport": odds_event.get("sport_title"),
            "start_time": start_str,
            "home_team": home,
            "away_team": away,
            "bookmakers_count": len(bookmakers),
            "bookmakers": bookmakers[:8],
            "best_odds": {
                home: best_home,
                away: best_away,
                "implied_probability": {
                    home: _implied_probability(best_home) if best_home else None,
                    away: _implied_probability(best_away) if best_away else None,
                },
            },
        }
        logger.info("Odds found: %s vs %s, %d bookmakers", home, away, len(bookmakers))
    else:
        data["data_gaps"].append("Матч не найден в The Odds API (возможно, ещё нет в расписании или игроки не найдены по имени)")

    # ── 2. Tennis stats ──────────────────────────────────────────────────────
    rows = await _load_data()

    if rows:
        name1 = _find_canonical(query1, rows)
        name2 = _find_canonical(query2, rows)

        if name1 and name2:
            matches1 = _player_matches(name1, rows)
            matches2 = _player_matches(name2, rows)
            rates1 = _surface_rates(name1, matches1)
            rates2 = _surface_rates(name2, matches2)
            h2h1, h2h2 = _h2h(name1, name2, rows)
            form1 = _recent_form(name1, matches1, 10)
            form2 = _recent_form(name2, matches2, 10)

            def surface_dict(rates: dict) -> dict:
                out = {}
                for surf, (w, t) in rates.items():
                    label = SURFACE_RU.get(surf, surf)
                    out[label] = {
                        "wins": w,
                        "total": t,
                        "win_pct": round(w / t * 100, 1) if t else 0,
                    }
                return out

            def recent_matches(name: str, matches: list) -> list[dict]:
                result = []
                for m in matches[:10]:
                    won = m.get("Winner", "").strip() == name
                    date_raw = m.get("Date", "")
                    try:
                        from datetime import datetime as dt
                        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
                            try:
                                date_str = dt.strptime(date_raw, fmt).strftime("%d.%m.%Y")
                                break
                            except ValueError:
                                date_str = date_raw
                    except Exception:
                        date_str = date_raw
                    result.append({
                        "result": "W" if won else "L",
                        "opponent": (m.get("Loser") if won else m.get("Winner", "")).strip(),
                        "surface": SURFACE_RU.get(m.get("Surface", "").strip(), m.get("Surface", "?")),
                        "tournament": m.get("Tournament", "?").strip(),
                        "date": date_str,
                    })
                return result

            total1 = len(matches1)
            wins1 = sum(1 for m in matches1 if m.get("Winner", "").strip() == name1)
            total2 = len(matches2)
            wins2 = sum(1 for m in matches2 if m.get("Winner", "").strip() == name2)

            data["tennis_stats"] = {
                "source": "tennis-data.co.uk (2022–2025)",
                "player1": {
                    "canonical_name": name1,
                    "total_matches": total1,
                    "overall_win_pct": round(wins1 / total1 * 100, 1) if total1 else 0,
                    "recent_form_last10": form1,
                    "wins_last10": form1.count("✅"),
                    "surface_win_pct": surface_dict(rates1),
                    "last_10_matches": recent_matches(name1, matches1),
                },
                "player2": {
                    "canonical_name": name2,
                    "total_matches": total2,
                    "overall_win_pct": round(wins2 / total2 * 100, 1) if total2 else 0,
                    "recent_form_last10": form2,
                    "wins_last10": form2.count("✅"),
                    "surface_win_pct": surface_dict(rates2),
                    "last_10_matches": recent_matches(name2, matches2),
                },
                "head_to_head": {
                    "player1_wins": h2h1,
                    "player2_wins": h2h2,
                    "total_meetings": h2h1 + h2h2,
                    "note": "Только матчи из базы 2022–2025" if h2h1 + h2h2 > 0 else "Встреч в базе не найдено",
                },
            }

            if h2h1 + h2h2 < 3:
                data["data_gaps"].append(f"Мало личных встреч в базе ({h2h1 + h2h2}), H2H менее показателен")

        elif not name1:
            data["data_gaps"].append(f"Игрок '{query1}' не найден в базе tennis-data.co.uk")
        elif not name2:
            data["data_gaps"].append(f"Игрок '{query2}' не найден в базе tennis-data.co.uk")
    else:
        data["data_gaps"].append("База данных tennis-data.co.uk недоступна")

    return data


def build_prompt(data: dict) -> str:
    json_str = json.dumps(data, ensure_ascii=False, indent=2)
    return (
        f"Вот данные о матче в формате JSON:\n\n"
        f"```json\n{json_str}\n```\n\n"
        f"Проведи детальный анализ строго по этим данным. "
        f"Все утверждения должны опираться на конкретные числа из JSON."
    )
