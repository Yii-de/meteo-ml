# Meteo ML web app: docker build -t meteo-ml . && docker run -p 8000:8000 -v "$PWD/data:/app/data" meteo-ml
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE config.yaml ./
COPY src ./src
COPY web ./web
# Editable install: the package finds config.yaml, web/ and data/ relative to the repository root.
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "meteo.api:app", "--host", "0.0.0.0", "--port", "8000"]
