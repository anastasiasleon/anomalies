# Локальный запуск BoilerNetGuard

Приложение — Streamlit-интерфейс (папки `src/`, `app.py`, зависимости из `requirements.txt`).
Оно не требует данных с диска: трафик и модели генерируются/обучаются при старте.

## Быстрый старт (из кода)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Сборка и запуск через Docker

```bash
docker build -t boiler-net-guard .
docker run -p 8080:8080 boiler-net-guard
```

Внутри контейнера Streamlit слушает порт `$PORT` (по умолчанию 8080).
Флаг `--server.address 0.0.0.0` обязателен для доступа снаружи контейнера.

## Проверка всего конвейера

```bash
python tests/test_smoke.py
```

## Файлы

- `app.py` — точка входа Streamlit.
- `src/` — генератор трафика, признаки потоков, модели и оценка.
- `Dockerfile` — образ для локального запуска.
- `.dockerignore` — исключения для контекста сборки.
- `DEPLOYMENT.md` — этот файл.
- `notebook_colab.ipynb` — ноутбук для Google Colab (открыть в Colab).

## Готовый zip-пакет

В корне рабочей папки лежит `boiler-net-guard-deploy.zip` — пакет со всеми файлами:
код приложения, зависимости, данные, `Dockerfile`, `.dockerignore`,
`notebook_colab.ipynb`, `DEPLOYMENT.md`.

Распаковать и развернуть можно так:

```bash
unzip boiler-net-guard-deploy.zip
cd <каталог после распаковки>
docker build -t boiler-net-guard .
docker run -p 8080:8080 boiler-net-guard
```
