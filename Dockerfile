FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY tensorstand/ ./tensorstand/
COPY LICENSE ./LICENSE

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "tensorstand", "--host", "0.0.0.0"]
