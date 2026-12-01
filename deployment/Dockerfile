FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/home/appuser \
    HF_HOME=/tmp/huggingface STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY docker/requirements-api.txt docker/requirements-dashboard.txt /tmp/
COPY deployment/requirements.txt /tmp/deployment-requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu" \
    && pip install --no-cache-dir -r /tmp/requirements-api.txt -r /tmp/requirements-dashboard.txt -r /tmp/deployment-requirements.txt \
    && useradd --create-home --uid 1000 appuser
COPY api /app/api
COPY src /app/src
COPY dashboard /app/dashboard
COPY deployment /app/deployment
COPY .streamlit /app/.streamlit
COPY reports/final_evaluation_manifest.json reports/final_test_results.json reports/model_inference_benchmark.json reports/traditional_validation_results.json reports/transformer_validation_results.json /app/reports/
USER appuser
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health',timeout=3).read()"
CMD ["python", "-m", "deployment.start"]
