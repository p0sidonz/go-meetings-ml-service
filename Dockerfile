FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create models directory
RUN mkdir -p /app/models/piper

# Copy application code
COPY . .

# Download Piper voice models (uncomment to include in build)
# RUN ./download_voices.sh

# Expose port
EXPOSE 5001

# Environment variables
ENV MODEL_CACHE_DIR=/app/models
ENV PYTHONUNBUFFERED=1

# Run the application with proxy headers support (for Traefik/Nginx)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5001", "--proxy-headers", "--forwarded-allow-ips", "*"]
