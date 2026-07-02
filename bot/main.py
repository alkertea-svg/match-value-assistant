import os
import logging
import httpx
from datetime import datetime, timezone
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from openai import AsyncOpenAI, RateLimitError, APIStatusError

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


async def odds_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    try:
        async with httpx.AsyncClient(timeout=10) as http:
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

        events = resp.json()
        if not events:
            await update.message.reply_text("ℹ️ Предстоящих событий не найдено.")
            return

        lines = ["🎲 *Предстоящие события и лучшие коэффициенты (топ 5):*\n"]
        for event in events[:5]:
            home = event.get("home_team", "?")
            away = event.get("away_team", "?")
            sport = event.get("sport_title", "?")
            commence = event.get("commence_time", "")
            try:
                dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
                dt_str = dt.strftime("%d.%m.%Y %H:%M UTC")
            except Exception:
                dt_str = commence

            best_home = best_draw = best_away = None
            for bookmaker in event.get("bookmakers", []):
                for market in bookmaker.get("markets", []):
                    if market.get("key") != "h2h":
                        continue
                    for outcome in market.get("outcomes", []):
                        name = outcome.get("name")
                        price = outcome.get("price", 0)
                        if name == home:
                            if best_home is None or price > best_home:
                                best_home = price
                        elif name == away:
                            if best_away is None or price > best_away:
                                best_away = price
                        elif name == "Draw":
                            if best_draw is None or price > best_draw:
                                best_draw = price

            odds_str = f"  • {home}: `{best_home or '—'}`\n  • {away}: `{best_away or '—'}`"
            if best_draw:
                odds_str += f"\n  • Ничья: `{best_draw}`"

            lines.append(
                f"🏆 *{home} vs {away}*\n"
                f"📅 _{sport} | {dt_str}_\n"
                f"{odds_str}\n"
            )

        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
        logger.info("Odds fetched: %d events shown", min(5, len(events)))

    except httpx.RequestError as e:
        logger.error("Odds API request error: %s", e)
        await update.message.reply_text(f"⚠️ Ошибка запроса к The Odds API: {e}")
    except Exception as e:
        logger.error("Unexpected error in /odds: %s", e)
        await update.message.reply_text(f"⚠️ Неожиданная ошибка: {e}")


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
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running with model: %s", MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
