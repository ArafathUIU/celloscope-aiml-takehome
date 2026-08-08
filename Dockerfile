FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

RUN groupadd -r app && useradd -r -g app -d /app app
RUN chown -R app:app /app

USER app
ENV HOME=/app

COPY --chown=app:app pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY --chown=app:app app ./app
COPY --chown=app:app index.html ./index.html

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
