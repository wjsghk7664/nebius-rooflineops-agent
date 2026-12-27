FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY rooflineops ./rooflineops

RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

ENV HOST=0.0.0.0
ENV PORT=8788
EXPOSE 8788

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8788\")}/api/health')"

CMD ["python", "-m", "rooflineops.server"]
