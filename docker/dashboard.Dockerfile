FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/home/appuser STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY docker/requirements-dashboard.txt /tmp/requirements-dashboard.txt
RUN pip install --no-cache-dir -r /tmp/requirements-dashboard.txt \
    && useradd --create-home --uid 10001 appuser
COPY dashboard /app/dashboard
COPY api/__init__.py api/schemas.py api/database_schemas.py /app/api/
COPY .streamlit /app/.streamlit
USER appuser
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
