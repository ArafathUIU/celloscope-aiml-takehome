FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# PaddlePaddle wheels require the OpenMP runtime (libgomp.so.1) at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r app && useradd -r -g app -d /app app
RUN chown -R app:app /app

USER app
ENV HOME=/app

COPY --chown=app:app pyproject.toml uv.lock .python-version ./
# Drop the uv download cache after install: it is not needed at runtime.
RUN uv sync --frozen --no-dev && rm -rf "$HOME/.cache/uv"

# PaddleX's OCR pipeline gate checks for the opencv-contrib-python distribution
# by name, but this project intentionally ships opencv-python-headless (which
# provides the same cv2 module). Patch the availability check so headless
# satisfies the OCR extra without installing opencv-contrib-python.
RUN .venv/bin/python - <<'PY'
import pathlib
from paddlex.utils import deps
path = pathlib.Path(deps.__file__)
source = path.read_text()
old = (
    "    version = get_dep_version(dep)\n"
    "    if version is None:\n"
    "        return False"
)
new = (
    "    if dep == \"opencv-contrib-python\":\n"
    "        dep = \"opencv-python-headless\"\n"
    "    version = get_dep_version(dep)\n"
    "    if version is None:\n"
    "        return False"
)
assert source.count(old) == 1, "unexpected deps.py layout"
path.write_text(source.replace(old, new, 1))
PY

COPY --chown=app:app app ./app
COPY --chown=app:app index.html ./index.html

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
