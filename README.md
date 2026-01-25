# ML Translation Service

Self-hosted translation (NLLB-200) and TTS (Piper) service for real-time meeting translation.

## Quick Start

### 1. Create Python virtual environment

```bash
cd ml-service
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Piper voice models

```bash
chmod +x download_voices.sh
./download_voices.sh
```

### 3. Run the service

```bash
# Development
uvicorn main:app --reload --port 5001

# Production
uvicorn main:app --host 0.0.0.0 --port 5001
```

### 4. Test endpoints

```bash
# Health check
curl https://ml-service.iankit.me/health

# List languages
curl https://ml-service.iankit.me/languages

# Translate
curl -X POST https://ml-service.iankit.me/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?", "source": "en", "target": "hi"}'

# TTS (returns WAV audio)
curl -X POST https://ml-service.iankit.me/speak \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "language": "en"}' \
  --output speech.wav

# Combined translate + TTS
curl -X POST https://ml-service.iankit.me/translate-and-speak \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?", "source": "en", "target": "hi"}'
```

## Docker

```bash
# Build
docker build -t ml-translation-service .

# Run
docker run -p 5001:5001 -v $(pwd)/models:/app/models ml-translation-service
```

## Environment Variables

- `MODEL_CACHE_DIR`: Directory to store downloaded models (default: `./models`)
- `PYTHONUNBUFFERED`: Set to `1` for real-time logging

## API Endpoints

| Endpoint               | Method | Description                    |
| ---------------------- | ------ | ------------------------------ |
| `/health`              | GET    | Health check with model status |
| `/languages`           | GET    | List supported languages       |
| `/translate`           | POST   | Translate text                 |
| `/speak`               | POST   | Text-to-speech (returns WAV)   |
| `/translate-and-speak` | POST   | Combined translation + TTS     |

## Supported Languages

Translation supports 28+ languages via NLLB-200. TTS currently supports:

- English (en_US)
- Hindi (hi_IN)
- French (fr_FR)
- Spanish (es_ES)
- German (de_DE)

More voices available at: https://github.com/rhasspy/piper/releases
