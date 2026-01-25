"""
ML Translation Service
Self-hosted NLLB Translation + Supertonic TTS for real-time meeting translation.
"""

import os
import io
import base64
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import torch
import numpy as np
import soundfile as sf
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from helper import (
    load_text_to_speech, 
    load_voice_style, 
    AVAILABLE_LANGS as SUPERTONIC_LANGS
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

# NLLB language codes mapping (ISO 639-1 to NLLB format)
LANG_CODE_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "de": "deu_Latn",
    "pt": "por_Latn",
    "ar": "arb_Arab",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ru": "rus_Cyrl",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "tr": "tur_Latn",
    "pl": "pol_Latn",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
}

# Model cache directory
MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "./models")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

# ============================================================================
# Global Model Instances
# ============================================================================

translation_model = None
translation_tokenizer = None
tts_model = None
tts_style = None
device = None

# ============================================================================
# Pydantic Models
# ============================================================================

class TranslateRequest(BaseModel):
    text: str
    source: str  # ISO 639-1 code like 'en'
    target: str  # ISO 639-1 code like 'hi'

class TranslateResponse(BaseModel):
    translatedText: str
    source: str
    target: str

class SpeakRequest(BaseModel):
    text: str
    language: str  # ISO 639-1 code like 'en'
    
class LanguageInfo(BaseModel):
    code: str
    name: str
    nllb_code: str
    has_tts: bool

class HealthResponse(BaseModel):
    status: str
    translation_model: str
    tts_ready: bool
    tts_languages: list[str]
    device: str

# ============================================================================
# Model Loading
# ============================================================================

def load_translation_model():
    """Load NLLB-200 distilled translation model."""
    global translation_model, translation_tokenizer, device
    
    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading translation model on device: {device}")
    
    model_name = "facebook/nllb-200-distilled-600M"
    
    logger.info(f"Loading NLLB tokenizer from {model_name}...")
    translation_tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=MODEL_CACHE_DIR
    )
    
    logger.info(f"Loading NLLB model from {model_name}...")
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        cache_dir=MODEL_CACHE_DIR,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    translation_model = translation_model.to(device)
    translation_model.eval()
    
    logger.info("Translation model loaded successfully!")

def load_supertonic_tts():
    """Load Supertonic TTS model."""
    global tts_model, tts_style
    
    onnx_dir = os.path.join(ASSETS_DIR, "onnx")
    voice_style_path = os.path.join(ASSETS_DIR, "voice_styles", "M1.json")
    
    if not os.path.exists(onnx_dir):
        logger.warning(f"Supertonic ONNX models not found at {onnx_dir}")
        logger.warning("TTS will be unavailable. Download models from HuggingFace.")
        return
    
    try:
        logger.info("Loading Supertonic TTS model...")
        tts_model = load_text_to_speech(onnx_dir, use_gpu=False)
        tts_style = load_voice_style([voice_style_path])
        logger.info(f"Supertonic TTS loaded! Supported languages: {SUPERTONIC_LANGS}")
    except Exception as e:
        logger.error(f"Failed to load Supertonic TTS: {e}")
        tts_model = None

# ============================================================================
# FastAPI App
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    logger.info("Starting ML Translation Service...")
    
    # Load translation model
    try:
        load_translation_model()
    except Exception as e:
        logger.error(f"Failed to load translation model: {e}")
        raise
    
    # Load TTS (optional, don't fail if unavailable)
    try:
        load_supertonic_tts()
    except Exception as e:
        logger.warning(f"TTS initialization failed: {e}")
    
    logger.info("ML Translation Service ready!")
    yield
    
    # Cleanup
    logger.info("Shutting down ML Translation Service...")

app = FastAPI(
    title="ML Translation Service",
    description="Self-hosted translation and TTS for real-time meetings",
    version="2.0.0",
    lifespan=lifespan
)

# CORS for cross-origin requests from the meeting app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        translation_model="nllb-200-distilled-600M" if translation_model else "not loaded",
        tts_ready=tts_model is not None,
        tts_languages=SUPERTONIC_LANGS if tts_model else [],
        device=device or "unknown"
    )

@app.get("/languages")
async def list_languages():
    """List supported languages."""
    languages = []
    for code, nllb_code in LANG_CODE_MAP.items():
        languages.append(LanguageInfo(
            code=code,
            name=get_language_name(code),
            nllb_code=nllb_code,
            has_tts=code in SUPERTONIC_LANGS
        ))
    return {"languages": languages}

@app.post("/translate", response_model=TranslateResponse)
async def translate(request: TranslateRequest):
    """Translate text from source to target language."""
    if translation_model is None:
        raise HTTPException(status_code=503, detail="Translation model not loaded")
    
    source_lang = request.source.split("-")[0].lower()  # 'en-US' -> 'en'
    target_lang = request.target.split("-")[0].lower()  # 'hi-IN' -> 'hi'
    
    # Validate languages
    if source_lang not in LANG_CODE_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported source language: {source_lang}")
    if target_lang not in LANG_CODE_MAP:
        raise HTTPException(status_code=400, detail=f"Unsupported target language: {target_lang}")
    
    # Same language - return as is
    if source_lang == target_lang:
        return TranslateResponse(
            translatedText=request.text,
            source=source_lang,
            target=target_lang
        )
    
    try:
        # Set source language
        translation_tokenizer.src_lang = LANG_CODE_MAP[source_lang]
        
        # Tokenize
        inputs = translation_tokenizer(
            request.text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)
        
        # Generate translation
        target_lang_id = translation_tokenizer.convert_tokens_to_ids(LANG_CODE_MAP[target_lang])
        
        with torch.no_grad():
            outputs = translation_model.generate(
                **inputs,
                forced_bos_token_id=target_lang_id,
                max_new_tokens=256,
                num_beams=4,
                early_stopping=True
            )
        
        # Decode
        translated_text = translation_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        logger.info(f"Translated [{source_lang}→{target_lang}]: '{request.text[:50]}...' → '{translated_text[:50]}...'")
        
        return TranslateResponse(
            translatedText=translated_text,
            source=source_lang,
            target=target_lang
        )
        
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

@app.post("/speak")
async def speak(request: SpeakRequest):
    """Convert text to speech using Supertonic TTS. Returns WAV audio."""
    if tts_model is None:
        raise HTTPException(status_code=503, detail="TTS not available. Supertonic models not loaded.")
    
    lang = request.language.split("-")[0].lower()
    
    if lang not in SUPERTONIC_LANGS:
        raise HTTPException(
            status_code=400, 
            detail=f"TTS not available for '{lang}'. Supported: {SUPERTONIC_LANGS}"
        )
    
    try:
        # Generate audio
        wav, duration = tts_model(
            request.text,
            lang,
            tts_style,
            total_step=5,  # Fast inference
            speed=1.05
        )
        
        # Trim to actual duration
        wav_trimmed = wav[0, :int(tts_model.sample_rate * duration[0].item())]
        
        # Convert to WAV bytes
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, wav_trimmed, tts_model.sample_rate, format='WAV')
        wav_data = wav_buffer.getvalue()
        
        return Response(
            content=wav_data,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "inline; filename=speech.wav"
            }
        )
        
    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")

@app.post("/translate-and-speak")
async def translate_and_speak(request: TranslateRequest):
    """
    Combined endpoint: Translate text and return both translated text and audio.
    Returns JSON with translatedText and audio as base64.
    """
    # First translate
    translate_response = await translate(request)
    
    result = {
        "translatedText": translate_response.translatedText,
        "source": translate_response.source,
        "target": translate_response.target,
        "audio": None
    }
    
    # Then TTS if available for target language
    target_lang = translate_response.target
    if tts_model is not None and target_lang in SUPERTONIC_LANGS:
        try:
            speak_request = SpeakRequest(
                text=translate_response.translatedText,
                language=target_lang
            )
            audio_response = await speak(speak_request)
            result["audio"] = base64.b64encode(audio_response.body).decode("utf-8")
        except Exception as e:
            logger.warning(f"TTS generation failed: {e}")
    else:
        logger.info(f"TTS not available for {target_lang}, client will use browser TTS")
    
    return result

# ============================================================================
# Utility Functions
# ============================================================================

def get_language_name(code: str) -> str:
    """Get human-readable language name from ISO code."""
    names = {
        "en": "English",
        "hi": "Hindi",
        "fr": "French",
        "es": "Spanish",
        "de": "German",
        "pt": "Portuguese",
        "ar": "Arabic",
        "zh": "Chinese",
        "ja": "Japanese",
        "ko": "Korean",
        "ru": "Russian",
        "it": "Italian",
        "nl": "Dutch",
        "tr": "Turkish",
        "pl": "Polish",
        "vi": "Vietnamese",
        "th": "Thai",
        "id": "Indonesian",
        "ms": "Malay",
        "bn": "Bengali",
        "ta": "Tamil",
        "te": "Telugu",
        "mr": "Marathi",
        "gu": "Gujarati",
        "kn": "Kannada",
        "ml": "Malayalam",
        "pa": "Punjabi",
        "ur": "Urdu",
    }
    return names.get(code, code)

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5001)
