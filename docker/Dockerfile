ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 bash && rm -rf /var/lib/apt/lists/*
COPY docker/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY eta/ eta/
COPY tests/ tests/
COPY benchmarks/ benchmarks/
COPY reproduce.sh .
CMD ["python", "-m", "pytest", "-q"]
