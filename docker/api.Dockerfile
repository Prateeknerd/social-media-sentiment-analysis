FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/home/appuser
WORKDIR /app
COPY docker/requirements-api.txt /tmp/requirements-api.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu" \
    && pip install --no-cache-dir -r /tmp/requirements-api.txt \
    && useradd --create-home --uid 10001 appuser
COPY api /app/api
COPY src /app/src
COPY migrations /app/migrations
COPY alembic.ini /app/alembic.ini
COPY reports/final_evaluation_manifest.json reports/final_test_results.json reports/model_inference_benchmark.json reports/traditional_validation_results.json reports/transformer_validation_results.json /app/reports/
USER appuser
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
