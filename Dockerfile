FROM ghcr.io/astral-sh/uv:0.9.10 AS uv
FROM python:3.12-slim-bookworm AS base

FROM base AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra inference --extra inference-cpu --extra serve
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra inference --extra inference-cpu --extra serve

FROM base
ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
RUN mkdir -p /cache/huggingface/hub /plans && chown -R 10001:10001 /cache /plans
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["guardrail-tuner", "serve", "--host", "0.0.0.0"]
CMD ["--config", "/plans/plan.json", "--port", "8000"]
