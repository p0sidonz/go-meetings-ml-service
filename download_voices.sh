#!/bin/bash

# Download Piper TTS voice models
# Run this script to download voice models for supported languages

set -e

MODELS_DIR="${MODEL_CACHE_DIR:-./models}/piper"
mkdir -p "$MODELS_DIR"

PIPER_RELEASE="https://github.com/rhasspy/piper/releases/download/v1.2.0"

echo "Downloading Piper voice models to $MODELS_DIR..."

# English (US) - Lessac Medium
echo "Downloading English (en_US-lessac-medium)..."
wget -q -O "$MODELS_DIR/en_US-lessac-medium.onnx" \
    "$PIPER_RELEASE/voice-en_US-lessac-medium.onnx"
wget -q -O "$MODELS_DIR/en_US-lessac-medium.onnx.json" \
    "$PIPER_RELEASE/voice-en_US-lessac-medium.onnx.json"

# Hindi (India) - Swara Medium
echo "Downloading Hindi (hi_IN-swara-medium)..."
wget -q -O "$MODELS_DIR/hi_IN-swara-medium.onnx" \
    "$PIPER_RELEASE/voice-hi_IN-swara-medium.onnx" || \
    echo "Warning: Hindi voice not available, skipping..."
wget -q -O "$MODELS_DIR/hi_IN-swara-medium.onnx.json" \
    "$PIPER_RELEASE/voice-hi_IN-swara-medium.onnx.json" || true

# French (France) - UPMC Medium
echo "Downloading French (fr_FR-upmc-medium)..."
wget -q -O "$MODELS_DIR/fr_FR-upmc-medium.onnx" \
    "$PIPER_RELEASE/voice-fr_FR-upmc-medium.onnx" || \
    echo "Warning: French voice not available, skipping..."
wget -q -O "$MODELS_DIR/fr_FR-upmc-medium.onnx.json" \
    "$PIPER_RELEASE/voice-fr_FR-upmc-medium.onnx.json" || true

# Spanish (Spain) - Davefx Medium
echo "Downloading Spanish (es_ES-davefx-medium)..."
wget -q -O "$MODELS_DIR/es_ES-davefx-medium.onnx" \
    "$PIPER_RELEASE/voice-es_ES-davefx-medium.onnx" || \
    echo "Warning: Spanish voice not available, skipping..."
wget -q -O "$MODELS_DIR/es_ES-davefx-medium.onnx.json" \
    "$PIPER_RELEASE/voice-es_ES-davefx-medium.onnx.json" || true

# German (Germany) - Thorsten Medium
echo "Downloading German (de_DE-thorsten-medium)..."
wget -q -O "$MODELS_DIR/de_DE-thorsten-medium.onnx" \
    "$PIPER_RELEASE/voice-de_DE-thorsten-medium.onnx" || \
    echo "Warning: German voice not available, skipping..."
wget -q -O "$MODELS_DIR/de_DE-thorsten-medium.onnx.json" \
    "$PIPER_RELEASE/voice-de_DE-thorsten-medium.onnx.json" || true

echo ""
echo "Voice models downloaded successfully!"
echo "Models location: $MODELS_DIR"
ls -la "$MODELS_DIR"
