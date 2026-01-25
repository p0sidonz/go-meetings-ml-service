FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libsndfile1 \
    ffmpeg \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create directories
RUN mkdir -p /app/models /app/assets/onnx /app/assets/voice_styles

# Download Supertonic TTS models from Hugging Face
RUN curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/duration_predictor.onnx" -o /app/assets/onnx/duration_predictor.onnx && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/text_encoder.onnx" -o /app/assets/onnx/text_encoder.onnx && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/vector_estimator.onnx" -o /app/assets/onnx/vector_estimator.onnx && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/vocoder.onnx" -o /app/assets/onnx/vocoder.onnx && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/tts.json" -o /app/assets/onnx/tts.json && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/unicode_indexer.json" -o /app/assets/onnx/unicode_indexer.json

# Download voice styles
RUN curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M1.json" -o /app/assets/voice_styles/M1.json && \
    curl -L "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F1.json" -o /app/assets/voice_styles/F1.json

# Copy application code
COPY . .

# Expose port
EXPOSE 5001

# Environment variables
ENV MODEL_CACHE_DIR=/app/models
ENV PYTHONUNBUFFERED=1

# Run the application with proxy headers support (for Traefik/Nginx)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5001", "--proxy-headers", "--forwarded-allow-ips", "*"]
