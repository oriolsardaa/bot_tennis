FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/tml-data/ ./data/tml-data/
COPY models/ ./models/

RUN mkdir -p /app/logs /app/reports /app/data

# Pass TELEGRAM_BOT_TOKEN and ALLOWED_CHAT_ID at runtime via --env-file .env
CMD ["python", "-m", "src.bot"]
