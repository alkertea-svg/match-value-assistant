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


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hello! I'm an AI-powered bot. Send me a message and I'll respond."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Just send me any text message and I'll reply using DeepSeek via OpenRouter."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_message = update.message.text
    logger.info("Received message from %s: %s", update.effective_user.username, user_message)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": user_message}],
            max_tokens=1000,
        )
        reply = response.choices[0].message.content
        logger.info("OpenRouter response received")
    except RateLimitError as e:
        logger.error("RateLimitError: %s", e)
        reply = f"Rate limit error: {e}"
    except APIStatusError as e:
        logger.error("APIStatusError %s: %s", e.status_code, e.message)
        reply = f"API error {e.status_code}: {e.message}"
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        reply = f"Unexpected error: {e}"

    await update.message.reply_text(reply)


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running with model: %s", MODEL)
    app.run_polling()


if __name__ == "__main__":
    main()
