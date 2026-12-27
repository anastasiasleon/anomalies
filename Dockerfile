# BoilerNetGuard — Streamlit-интерфейс (локальный запуск)
# Контейнер слушает порт 8080.

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# 1) зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) код приложения (app.py + src/)
COPY . .

# 3) порт
EXPOSE 8080

CMD ["sh", "-c", "streamlit run app.py --server.address 0.0.0.0 --server.port 8080 --server.headless=true"]
