"""
/analyze command helpers.

fetch_odds_data  — The Odds API (live + upcoming), hard source-of-truth for match existence.
fetch_stats_data — tennis-data.co.uk (historical only, called AFTER match confirmed in Odds API).
build_prompt     — Assembles the JSON payload for DeepSeek.
"""
import json
import logging
from datetime import datetime, timezone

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

Тебе передан строго структурированный JSON с данными о матче из двух источников:
1. "odds_api_data" — актуальные данные матча из The Odds API (коэффициенты, статус, начало, счёт).
2. "historical_stats" — историческая статистика из tennis-data.co.uk (H2H, последние матчи, покрытие).

СТРОГИЕ ПРАВИЛА:
- Анализируй ТОЛЬКО предоставленный матч — конкретный, актуальный, из The Odds API.
- НЕ выдумывай турниры, даты, коэффициенты, счёт, покрытие корта или любые другие факты.
- Если матч в статусе LIVE — обязательно учти текущий счёт в анализе ценности ставок.
- Если каких-то данных нет в JSON — явно укажи, что данные отсутствуют.
- Все вероятности и выводы обосновывай КОНКРЕТНЫМИ числами из JSON.
- Никогда не выдумывай live-счёт, если его нет в данных.
- Отвечай строго на русском языке.

Формат ответа (Markdown):

🎾 *[Игрок 1] vs [Игрок 2]*
[🔴 LIVE | 🕒 Предстоящий матч]

---

📋 *Актуальные данные матча (The Odds API)*
• Статус: [LIVE / Предстоящий]
• [Если LIVE]: Счёт: [счёт из JSON или "недоступен"]
• Начало: [commence_time из JSON]
• Лучшие коэффициенты: [из JSON]
• Подразумеваемые вероятности: [из JSON]

---

📊 *Историческая статистика (tennis-data.co.uk)*
• [Игрок 1]: [матчей, % побед, форма]
• [Игрок 2]: [матчей, % побед, форма]
• H2H: [из JSON]
• Покрытие: [из JSON если есть]

---

🎯 *Вероятность победы*
• [Игрок 1]: X%
• [Игрок 2]: X%
[Обоснование числами из обоих источников]

💰 *Value Bet*
[Конкретная ставка с обоснованием через коэффициенты и статистику из JSON.
Если матч LIVE — учти текущий счёт при оценке ценности.]

⚠️ *Уровень риска*: Низкий / Средний / Высокий

📈 *Прогноз*
[Прогноз с обоснованием строго из данных JSON.]

📝 *Вывод*
[3–5 предложений. Только факты из JSON.]"""


async def fetch_odds_data(player1: str, player2: str, api_key: str) -> dict | None:
    """Search The Odds API (upcoming + live) for a tennis match.

    Returns an enriched dict if found, None if not found.
    Live score is fetched from the scores endpoint when match has started.
    """
    p1_lc = player1.lower()
    p2_lc = player2.lower()

    try:
        async with httpx.AsyncClient(timeout=20) as http:
            # Step A: get upcoming/live odds (covers all sports including in-play)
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
            logger.warning("Odds API odds endpoint %s: %s", resp.status_code, resp.text[:300])
            return None

        events = resp.json()
        matched_event = None
        for event in events:
            home = event.get("home_team", "")
            away = event.get("away_team", "")
            if (
                (p1_lc in home.lower() or p1_lc in away.lower()) and
                (p2_lc in home.lower() or p2_lc in away.lower())
            ):
                matched_event = event
                break

        if not matched_event:
            return None

        home = matched_event.get("home_team", "")
        away = matched_event.get("away_team", "")
        sport_key = matched_event.get("sport_key", "")
        event_id = matched_event.get("id", "")
        commence_raw = matched_event.get("commence_time", "")

        # Determine live vs upcoming
        now_utc = datetime.now(timezone.utc)
        try:
            commence_dt = datetime.fromisoformat(commence_raw.replace("Z", "+00:00"))
            is_live = commence_dt <= now_utc
            start_str = commence_dt.strftime("%d.%m.%Y %H:%M UTC")
        except Exception:
            is_live = False
            start_str = commence_raw

        # Step B: if live (or recently started), try to get score
        live_score = None
        if is_live and sport_key:
            try:
                async with httpx.AsyncClient(timeout=10) as http:
                    score_resp = await http.get(
                        f"https://api.the-odds-api.com/v4/sports/{sport_key}/scores/",
                        params={"apiKey": api_key, "daysFrom": 1},
                    )
                if score_resp.status_code == 200:
                    for se in score_resp.json():
                        if se.get("id") == event_id or (
                            se.get("home_team", "").lower() == home.lower() and
                            se.get("away_team", "").lower() == away.lower()
                        ):
                            completed = se.get("completed", False)
                            scores = se.get("scores")
                            if scores:
                                score_parts = []
                                for s in scores:
                                    score_parts.append(f"{s['name']} {s['score']}")
                                live_score = " | ".join(score_parts)
                                if completed:
                                    is_live = False
                            break
            except Exception as e:
                logger.warning("Scores endpoint error: %s", e)

        # Build bookmakers list
        bookmakers = []
        for bk in matched_event.get("bookmakers", []):
            for market in bk.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                odds_map = {o["name"]: o["price"] for o in market.get("outcomes", [])}
                if odds_map.get(home) and odds_map.get(away):
                    entry = {
                        "bookmaker": bk.get("title", bk.get("key")),
                        home: odds_map[home],
                        away: odds_map[away],
                    }
                    if odds_map.get("Draw"):
                        entry["Draw"] = odds_map["Draw"]
                    bookmakers.append(entry)

        def best_odds(key: str) -> float | None:
            vals = [b[key] for b in bookmakers if b.get(key)]
            return max(vals) if vals else None

        bh = best_odds(home)
        ba = best_odds(away)

        result = {
            "sport": matched_event.get("sport_title"),
            "sport_key": sport_key,
            "home_team": home,
            "away_team": away,
            "is_live": is_live,
            "start_time": start_str,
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
        if live_score is not None:
            result["live_score"] = live_score

        logger.info(
            "Odds API match found: %s vs %s | live=%s | score=%s | bookmakers=%d",
            home, away, is_live, live_score, len(bookmakers),
        )
        return result

    except Exception as e:
        logger.error("fetch_odds_data error: %s", e)
        raise


async def fetch_stats_data(player1: str, player2: str) -> tuple[dict | None, list[str]]:
    """Load historical tennis CSV data. Returns (stats_dict, gaps_list).
    Call ONLY after match is confirmed in The Odds API."""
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
            date_str = date_raw
            for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
                try:
                    date_str = datetime.strptime(date_raw, fmt).strftime("%d.%m.%Y")
                    break
                except ValueError:
                    pass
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
        "source": "tennis-data.co.uk (2022–2025, исторические данные)",
        "note": "Используется ТОЛЬКО для исторической статистики. Не является источником информации о текущем матче.",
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


def build_odds_based_analysis(odds_data: dict, stats_data: dict | None = None) -> str:
    """Build a local, instant analysis from Odds API data (no AI call).
    Used for LIVE matches and as DeepSeek fallback."""
    home = odds_data.get("home_team", "?")
    away = odds_data.get("away_team", "?")
    is_live = odds_data.get("is_live", False)
    score = odds_data.get("live_score")
    start_time = odds_data.get("start_time", "—")
    bookmakers_count = odds_data.get("bookmakers_count", 0)
    best = odds_data.get("best_odds", {})

    odds_home = best.get(home)
    odds_away = best.get(away)

    # Normalized implied probabilities
    if odds_home and odds_away:
        raw_home = 1 / odds_home
        raw_away = 1 / odds_away
        total = raw_home + raw_away
        pct_home = round(raw_home / total * 100, 1)
        pct_away = round(raw_away / total * 100, 1)
        odds_block = (
            f"💰 *Лучшие коэффициенты*\n"
            f"• {home}: `{odds_home}` → {pct_home}%\n"
            f"• {away}: `{odds_away}` → {pct_away}%\n"
            f"_(нормализованные подразумеваемые вероятности)_"
        )
        if pct_home > pct_away:
            fav, fav_pct, und, und_pct, und_odds = home, pct_home, away, pct_away, odds_away
        else:
            fav, fav_pct, und, und_pct, und_odds = away, pct_away, home, pct_home, odds_home
        value_note = (
            f"• Фаворит по линии: *{fav}* ({fav_pct}%)\n"
            f"• Аутсайдер: *{und}* ({und_pct}%, кэф {und_odds})\n"
        )
    else:
        odds_block = "💰 *Коэффициенты*: недоступны"
        value_note = ""

    # Score / status block
    if is_live:
        status_icon = "🔴 *LIVE*"
        if score:
            score_block = f"🎾 *Счёт*: {score}"
        else:
            score_block = "🎾 *Счёт*: недоступен в API"
        rec = (
            "⚡ *Рекомендация*: Для live-матча без полных данных лучше не входить агрессивно. "
            "Дождитесь счёта или обновления линии."
        )
    else:
        status_icon = "🕒 *Предстоящий матч*"
        score_block = f"📅 Начало: {start_time}"
        rec = "⚡ *Рекомендация*: Следите за обновлением линии перед матчем."

    # H2H from historical stats if available
    h2h_block = ""
    if stats_data:
        h2h = stats_data.get("head_to_head", {})
        p1_wins = h2h.get("player1_wins", 0)
        p2_wins = h2h.get("player2_wins", 0)
        total_h2h = p1_wins + p2_wins
        if total_h2h > 0:
            cn1 = stats_data["player1"]["canonical_name"]
            cn2 = stats_data["player2"]["canonical_name"]
            h2h_block = (
                f"\n📊 *H2H* (tennis-data.co.uk): "
                f"{cn1} {p1_wins}–{p2_wins} {cn2}"
            )

    lines = [
        f"🎾 *{home} vs {away}*",
        status_icon,
        score_block,
        f"📋 Букмекеров в линии: {bookmakers_count}",
        "",
        odds_block,
        "",
        value_note.strip() if value_note else "",
        h2h_block,
        "",
        "⚠️ *Уровень риска*: Высокий",
        rec,
    ]
    return "\n".join(line for line in lines if line != "")


def build_prompt(odds_data: dict, stats_data: dict | None, stats_gaps: list[str]) -> str:
    payload = {
        "instruction": (
            "Analyze ONLY the provided current/upcoming/live match from The Odds API. "
            "Do not invent tournaments, dates, odds, live status, schedules, or scores. "
            "If data is missing, say it is missing. "
            "If the match is live, include the current score in the analysis and explain "
            "how the live situation affects betting value. Never invent live scores."
        ),
        "odds_api_data": odds_data,
        "historical_stats": stats_data,
        "historical_stats_gaps": stats_gaps if stats_gaps else None,
    }
    json_str = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        f"Данные о матче (JSON):\n\n```json\n{json_str}\n```\n\n"
        "Проведи детальный анализ строго по этим данным. "
        "Чётко разделяй данные из The Odds API и исторические данные из tennis-data.co.uk. "
        "Все утверждения обосновывай конкретными числами из JSON."
    )
