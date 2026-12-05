# Yubi High-Precision Bond Pricing Engine - Production Container
FROM python:3.11-slim

WORKDIR /app

# Install exact pinned dependencies
COPY pyproject.toml ./
COPY poetry.lock* ./
RUN pip install --no-cache-dir poetry && \
    poetry export -f requirements.txt --without-hashes -o requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY tests/ ./tests/

# Run verification
RUN python -m pytest tests/ -v --tb=short

# Expose API port
EXPOSE 8000

# One-command execution entry point
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]