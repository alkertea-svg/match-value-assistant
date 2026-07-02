import os
import logging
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
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running with model: %s", MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
