# Meteo ML web app: docker build -t meteo-ml . && docker run -p 8000:8000 -v meteo-data:/app/data meteo-ml
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE config.yaml ./
COPY src ./src
# Editable install: the package finds config.yaml, web/ and data/ relative to the repository root.
RUN pip install --no-cache-dir -e .
# Static pages last, so editing them does not re-run the install layer.
COPY web ./web

RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /app/results \
    && chown -R app:app /app/data /app/results

USER app

EXPOSE 8000
CMD ["uvicorn", "meteo.api:app", "--host", "0.0.0.0", "--port", "8000"]
