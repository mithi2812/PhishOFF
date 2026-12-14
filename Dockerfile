FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd --create-home phishoff && mkdir -p /app/logs && chown -R phishoff /app
USER phishoff

EXPOSE 8080

# Web dashboard + REST API (/api/check, /api/stats). Add --demo to start with sample traffic.
CMD ["python", "main.py", "web", "--host", "0.0.0.0", "--port", "8080", "--log", "/app/logs/phishoff.log.jsonl"]
