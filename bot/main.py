import os
import logging
import httpx
from datetime import datetime, timezone
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from openai import AsyncOpenAI, RateLimitError, APIStatusError
from tennis_stats import get_tennis_stats
from analyze import fetch_odds_data, fetch_stats_data, build_prompt, build_odds_based_analysis, ANALYZE_SYSTEM_PROMPT

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENAI_API_KEY"]
ODDS_API_KEY = os.environ["ODDS_API_KEY"]

client = AsyncOpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)

MODEL = "deepseek/deepseek-r1-0528"


async def normalize_tennis_players_with_ai(raw_player1: str, raw_player2: str) -> tuple[str, str]:
    """Convert any input (Russian, misspelled, partial) to official ATP/WTA English names via DeepSeek.
    Falls back to original input if AI call fails or returns invalid JSON."""
    import json as _json
    prompt = (
        "Convert these tennis player names to their official ATP/WTA English names. "
        "Return ONLY valid JSON with no extra text:\n"
        '{"player1": "...", "player2": "..."}\n\n'
        f"Input:\nplayer1: {raw_player1}\nplayer2: {raw_player2}"
    )
    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a tennis player name normalizer. Return ONLY valid JSON."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=60,
        )
        text = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        data = _json.loads(text)
        p1 = str(data.get("player1", raw_player1)).strip() or raw_player1
        p2 = str(data.get("player2", raw_player2)).strip() or raw_player2
        logger.info("Name normalization: '%s' -> '%s', '%s' -> '%s'", raw_player1, p1, raw_player2, p2)
        return p1, p2
    except Exception as e:
        logger.warning("Name normalization failed (%s), using raw input", e)
        return raw_player1, raw_player2

SYSTEM_PROMPT = """Ты — профессиональный ассистент по спортивным ставкам. Всегда отвечай на русском языке, если пользователь не попросит иначе.

Ты специализируешься на анализе матчей по футболу и теннису.

Когда пользователь отправляет два имени игрока или два названия команды — автоматически расценивай это как запрос на анализ матча между ними.

Для каждого анализа матча строго используй следующий формат Markdown:

🏟 *[Команда/Игрок 1] vs [Команда/Игрок 2]*
📅 _[Вид спорта | Турнир/Лига если известно]_

---

📊 *Анализ матча*

🎯 *Вероятность победы:*
• [Команда/Игрок 1]: X%
• Ничья (если применимо): X%
• [Команда/Игрок 2]: X%

💰 *Value Bet (Ценность ставки):*
• [опиши наиболее ценную ставку и почему]

⚠️ *Уровень риска:* Низкий / Средний / Высокий

📈 *Прогноз счёта/сетов:* [прогноз]

🏆 *Лучшие рынки для ставок:*
• [рынок 1]
• [рынок 2]
• [рынок 3]

🔢 *Уверенность:* X/10

📝 *Краткое объяснение:*
[2-4 предложения с обоснованием прогноза]

---

На другие вопросы отвечай кратко и по делу, оставаясь в роли эксперта по спортивным ставкам."""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "👋 Привет! Я — профессиональный ассистент по спортивным ставкам.\n\n"
        "Отправь мне два названия команд или имена игроков, и я сделаю полный анализ матча:\n\n"
        "• Вероятности победы\n"
        "• Value Bet\n"
        "• Уровень риска\n"
        "• Прогноз счёта\n"
        "• Лучшие рынки\n"
        "• Уверенность 1–10\n\n"
        "Пример: _Реал Мадрид — Барселона_ или _Джокович — Надаль_",
        parse_mode="Markdown",
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📖 *Как пользоваться ботом:*\n\n"
        "Просто отправь два названия команд или имени игроков — я автоматически проанализирую матч.\n\n"
        "*Примеры:*\n"
        "• `Манчестер Сити — Ливерпуль`\n"
        "• `Федерер Надаль`\n"
        "• `Bayern vs Dortmund`\n\n"
        "Также можно задать любой вопрос о ставках, стратегиях или спорте.",
        parse_mode="Markdown",
    )


DEFAULT_SPORT_PREFIXES = [
    "tennis_atp",
    "tennis_wta",
    "soccer_",
    "basketball_nba",
    "icehockey_nhl",
]

SPORT_FILTER_MAP = {
    "tennis":     ["tennis_atp", "tennis_wta"],
    "atp":        ["tennis_atp"],
    "wta":        ["tennis_wta"],
    "football":   ["soccer_"],
    "soccer":     ["soccer_"],
    "basketball": ["basketball_"],
    "nba":        ["basketball_nba"],
    "hockey":     ["icehockey_"],
    "nhl":        ["icehockey_nhl"],
}

SPORT_EMOJI = {
    "tennis":      "🎾",
    "soccer":      "⚽",
    "basketball":  "🏀",
    "icehockey":   "🏒",
}


def _sport_emoji(sport_key: str) -> str:
    for prefix, emoji in SPORT_EMOJI.items():
        if sport_key.startswith(prefix):
            return emoji
    return "🏆"


def _matches_filter(sport_key: str, prefixes: list[str]) -> bool:
    return any(sport_key.startswith(p) for p in prefixes)


def _pick_bookmaker(event: dict, home: str, away: str):
    """Return (bookmaker_name, home_odds, away_odds, draw_odds) from Pinnacle if
    available, otherwise the bookmaker with the highest home odds."""
    bookmakers = event.get("bookmakers", [])
    if not bookmakers:
        return None, None, None, None

    preferred = next((b for b in bookmakers if "pinnacle" in b.get("key", "").lower()), None)
    candidates = [preferred] + [b for b in bookmakers if b is not preferred]

    best = (None, None, None, None)
    for bk in candidates:
        if bk is None:
            continue
        for market in bk.get("markets", []):
            if market.get("key") != "h2h":
                continue
            odds = {o["name"]: o["price"] for o in market.get("outcomes", [])}
            h = odds.get(home)
            a = odds.get(away)
            d = odds.get("Draw")
            if h and a:
                if best[1] is None or h > best[1]:
                    best = (bk.get("title", bk.get("key", "?")), h, a, d)
        if preferred and best[0]:
            break

    return best


def _format_event(event: dict) -> str:
    home = event.get("home_team", "?")
    away = event.get("away_team", "?")
    sport_key = event.get("sport_key", "")
    sport_title = event.get("sport_title", "?")
    commence = event.get("commence_time", "")

    try:
        dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
        time_str = dt.strftime("%d.%m %H:%M UTC")
    except Exception:
        time_str = commence

    emoji = _sport_emoji(sport_key)
    bk_name, home_odds, away_odds, draw_odds = _pick_bookmaker(event, home, away)

    lines = [
        f"{emoji} *{sport_title}*",
        f"",
        f"*{home} vs {away}*",
        f"",
    ]

    if bk_name:
        lines += [f"Букмекер: {bk_name}", f""]
        odds_lines = [f"Коэффициенты:", f"{home} {home_odds}", f"{away} {away_odds}"]
        if draw_odds:
            odds_lines.append(f"Ничья {draw_odds}")
        lines += odds_lines + [""]
    else:
        lines += ["_Коэффициенты недоступны_", ""]

    lines.append(f"Начало: {time_str}")
    return "\n".join(lines)


async def odds_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    sport_arg = " ".join(context.args).strip().lower() if context.args else ""
    prefixes = SPORT_FILTER_MAP.get(sport_arg, DEFAULT_SPORT_PREFIXES) if sport_arg else DEFAULT_SPORT_PREFIXES

    try:
        async with httpx.AsyncClient(timeout=15) as http:
            resp = await http.get(
                "https://api.the-odds-api.com/v4/sports/upcoming/odds/",
                params={
                    "apiKey": ODDS_API_KEY,
                    "regions": "eu",
                    "markets": "h2h",
                    "oddsFormat": "decimal",
                },
            )

        if resp.status_code != 200:
            await update.message.reply_text(
                f"⚠️ Ошибка The Odds API {resp.status_code}:\n{resp.text}"
            )
            return

        all_events = resp.json()
        filtered = [
            e for e in all_events
            if _matches_filter(e.get("sport_key", ""), prefixes)
        ]

        filtered.sort(key=lambda e: e.get("commence_time", ""))

        if not filtered:
            label = sport_arg if sport_arg else "выбранным видам спорта"
            await update.message.reply_text(f"ℹ️ Событий по *{label}* не найдено.", parse_mode="Markdown")
            return

        header = f"🎲 *Предстоящие события — топ 5*\n{'_(' + sport_arg + ')_' if sport_arg else ''}\n"
        blocks = [_format_event(e) for e in filtered[:5]]
        reply = header + "\n\n―――――――――――\n\n".join(blocks)

        await update.message.reply_text(reply, parse_mode="Markdown")
        logger.info("Odds fetched: %d events shown (filter: %s)", min(5, len(filtered)), sport_arg or "default")

    except httpx.RequestError as e:
        logger.error("Odds API request error: %s", e)
        await update.message.reply_text(f"⚠️ Ошибка запроса к The Odds API: {e}")
    except Exception as e:
        logger.error("Unexpected error in /odds: %s", e)
        await update.message.reply_text(f"⚠️ Неожиданная ошибка: {e}")


async def tennis_stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if not args:
        await update.message.reply_text(
            "ℹ️ Использование:\n"
            "`/tennis_stats Синнер Алькарас` — сравнить двух игроков\n"
            "`/tennis_stats Синнер` — статистика одного игрока",
            parse_mode="Markdown",
        )
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    await update.message.reply_text("⏳ Загружаю данные, это может занять несколько секунд...")

    try:
        if len(args) >= 2:
            result = await get_tennis_stats(args[0], " ".join(args[1:]))
        else:
            result = await get_tennis_stats(args[0])
        await update.message.reply_text(result, parse_mode="Markdown")
    except Exception as e:
        logger.error("tennis_stats error: %s", e)
        await update.message.reply_text(f"⚠️ Ошибка при получении статистики: {e}")


async def analyze_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if not args or len(args) < 2:
        await update.message.reply_text(
            "ℹ️ Использование:\n"
            "`/analyze Sinner Alcaraz`\n\n"
            "Команда собирает коэффициенты и статистику, затем передаёт данные в DeepSeek.",
            parse_mode="Markdown",
        )
        return

    raw1 = args[0]
    raw2 = " ".join(args[1:])
    chat_id = update.effective_chat.id

    # ── Step 0: AI name normalization ─────────────────────────────────────────
    player1, player2 = await normalize_tennis_players_with_ai(raw1, raw2)
    await update.message.reply_text(
        f"🔎 Распознал игроков: *{player1} vs {player2}*",
        parse_mode="Markdown",
    )

    # ── Step 1: The Odds API — hard gate ──────────────────────────────────────
    await update.message.reply_text("🔎 Ищу матч в актуальной линии букмекеров...")
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    odds_data = None
    try:
        odds_data = await fetch_odds_data(player1, player2, ODDS_API_KEY)
    except Exception as e:
        logger.error("Odds API error in /analyze: %s", e)
        await update.message.reply_text(
            f"❌ Ошибка при обращении к The Odds API: `{e}`\n"
            "Попробуйте позже или проверьте `/odds tennis`.",
            parse_mode="Markdown",
        )
        return

    # Hard stop: match not in Odds API
    if not odds_data:
        logger.info("/analyze: match %s vs %s not found in Odds API", player1, player2)
        await update.message.reply_text(
            "⚠️ Матч не найден среди предстоящих или live-событий в линии букмекеров.\n"
            "Я анализирую только актуальные матчи.\n"
            "Попробуйте проверить командой /odds tennis"
        )
        return

    is_live = odds_data.get("is_live", False)
    logger.info(
        "DEBUG /analyze branch check: is_live=%s start_time=%s player1=%s player2=%s",
        is_live, odds_data.get("start_time"), player1, player2,
    )
    await update.message.reply_text(
        f"[DEBUG] is_live={is_live} | start_time={odds_data.get('start_time', '?')}"
    )

    # ── LIVE branch: local fast analysis, no DeepSeek, no stats fetch ─────────
    if is_live:
        logger.info("DEBUG Branch = LIVE for %s vs %s — entering isolated block", player1, player2)
        await update.message.reply_text("🔴 LIVE detected\nBranch = LIVE\nReturning local analysis")
        try:
            score = odds_data.get("live_score")
            if score:
                status_line = f"🔴 LIVE | 🎾 Счёт: {score}"
            else:
                status_line = "🔴 LIVE | Счёт недоступен в API"
            await update.message.reply_text(
                f"Матч найден в линии. {status_line}\n"
                f"Букмекеров: {odds_data.get('bookmakers_count', 0)}\n"
                f"Для live-матча используется быстрый анализ по коэффициентам.",
            )
            local_reply = build_odds_based_analysis(odds_data, stats_data=None)
            logger.info("DEBUG build_odds_based_analysis returned %d chars", len(local_reply))
            # Send without Markdown to avoid parse errors
            await update.message.reply_text(local_reply)
            logger.info("DEBUG LIVE reply sent, calling return now")
        except Exception as live_exc:
            logger.error("DEBUG LIVE branch exception: %s", live_exc, exc_info=True)
            await update.message.reply_text(
                f"[DEBUG] LIVE branch exception: {live_exc}\n"
                "Используется текстовый fallback."
            )
            home = odds_data.get("home_team", player1)
            away = odds_data.get("away_team", player2)
            await update.message.reply_text(
                f"LIVE: {home} vs {away}\n"
                f"Букмекеров: {odds_data.get('bookmakers_count', 0)}\n"
                f"Счёт: {odds_data.get('live_score', 'недоступен')}"
            )
        logger.info("DEBUG LIVE branch finished — returning")
        return  # ← unconditional, outside the try/except

    # ── UPCOMING branch ────────────────────────────────────────────────────────
    logger.info("DEBUG Branch = UPCOMING for %s vs %s", player1, player2)
    await update.message.reply_text("Branch = UPCOMING")
    await update.message.reply_text(
        f"✅ Матч найден в линии.\n"
        f"🕒 Начало: {odds_data.get('start_time', '—')}\n"
        f"Букмекеров: {odds_data.get('bookmakers_count', 0)}"
    )

    # Step 2: Historical stats (tennis-data.co.uk) — only for upcoming
    await update.message.reply_text("✅ Матч найден в линии. Собираю статистику...")
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    stats_data = None
    stats_gaps = []
    try:
        stats_data, stats_gaps = await fetch_stats_data(player1, player2)
        if stats_data:
            p1 = stats_data["player1"]["canonical_name"]
            p2 = stats_data["player2"]["canonical_name"]
            h2h = stats_data["head_to_head"]
            await update.message.reply_text(
                f"✅ Историческая статистика загружена\n"
                f"• {p1}: {stats_data['player1']['total_matches']} матчей, "
                f"{stats_data['player1']['overall_win_pct']}% побед\n"
                f"• {p2}: {stats_data['player2']['total_matches']} матчей, "
                f"{stats_data['player2']['overall_win_pct']}% побед\n"
                f"• H2H: {h2h['player1_wins']}–{h2h['player2_wins']}"
            )
        else:
            gap_text = "\n".join(f"• {g}" for g in stats_gaps) or "Игроки не найдены в базе"
            await update.message.reply_text(
                f"⚠️ Историческая статистика недоступна:\n{gap_text}\n"
                "Анализ будет построен только на коэффициентах."
            )
    except Exception as e:
        logger.error("Stats step failed in /analyze: %s", e)
        stats_gaps.append(f"Ошибка загрузки статистики: {e}")
        await update.message.reply_text(
            f"⚠️ Ошибка при загрузке исторической статистики: `{e}`",
            parse_mode="Markdown",
        )

    # Step 3: DeepSeek
    await update.message.reply_text("🤖 Отправляю данные в DeepSeek...")
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    try:
        prompt = build_prompt(odds_data, stats_data, stats_gaps)
        logger.info(
            "Sending /analyze to DeepSeek: %s vs %s | stats=%s",
            player1, player2, bool(stats_data),
        )
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": ANALYZE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1200,
        )
        reply = (response.choices[0].message.content or "").strip()
        logger.info("DeepSeek response length for %s vs %s: %d chars", player1, player2, len(reply))

        if reply:
            await update.message.reply_text(reply, parse_mode="Markdown")
        else:
            logger.warning("DeepSeek returned empty content for %s vs %s", player1, player2)
            await update.message.reply_text(
                "⚠️ DeepSeek не вернул текст. Показываю краткий анализ по коэффициентам."
            )
            local_reply = build_odds_based_analysis(odds_data, stats_data)
            await update.message.reply_text(local_reply, parse_mode="Markdown")

    except RateLimitError as e:
        logger.error("RateLimitError in /analyze DeepSeek: %s", e)
        await update.message.reply_text(f"❌ Лимит запросов OpenRouter: `{e}`", parse_mode="Markdown")
    except APIStatusError as e:
        logger.error("APIStatusError in /analyze DeepSeek %s: %s", e.status_code, e.message)
        await update.message.reply_text(f"❌ Ошибка API {e.status_code}: `{e.message}`", parse_mode="Markdown")
    except Exception as e:
        logger.error("Unexpected error in /analyze DeepSeek: %s", e)
        await update.message.reply_text(
            "⚠️ DeepSeek не вернул текст. Показываю краткий анализ по коэффициентам."
        )
        local_reply = build_odds_based_analysis(odds_data, stats_data)
        await update.message.reply_text(local_reply, parse_mode="Markdown")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_message = update.message.text
    logger.info("Received message from %s: %s", update.effective_user.username, user_message)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=1000,
        )
        reply = response.choices[0].message.content
        logger.info("OpenRouter response received")
    except RateLimitError as e:
        logger.error("RateLimitError: %s", e)
        reply = f"⚠️ Ошибка лимита запросов: {e}"
    except APIStatusError as e:
        logger.error("APIStatusError %s: %s", e.status_code, e.message)
        reply = f"⚠️ Ошибка API {e.status_code}: {e.message}"
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        reply = f"⚠️ Неожиданная ошибка: {e}"

    await update.message.reply_text(reply, parse_mode="Markdown")


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("odds", odds_command))
    app.add_handler(CommandHandler("tennis_stats", tennis_stats_command))
    app.add_handler(CommandHandler("analyze", analyze_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running with model: %s", MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
