"""Higgs Audio v2 TTS Server.

Run on a remote machine with NVIDIA GPU:
    pip install -r requirements.txt
    cd higgs-audio && pip install -e .
    python server.py

FRIDAY sends text, gets back WAV audio.
"""

import io
import os
import time
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine
from boson_multimodal.data_types import ChatMLSample, Message

app = FastAPI(title="FRIDAY TTS Server", version="1.0")

# Global engine — loaded once at startup
engine: HiggsAudioServeEngine | None = None

GENERATION_MODEL = os.getenv("HIGGS_GENERATION_MODEL", "bosonai/higgs-audio-v2-generation-3B-base")
TOKENIZER_MODEL = os.getenv("HIGGS_TOKENIZER_MODEL", "bosonai/higgs-audio-v2-tokenizer")
DEVICE = os.getenv("HIGGS_DEVICE", "cuda")


class TTSRequest(BaseModel):
    text: str
    temperature: float = 0.3
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 2048


@app.on_event("startup")
def load_model():
    global engine
    print(f"[TTS] Loading Higgs Audio v2 on {DEVICE}...")
    print(f"[TTS] Generation model: {GENERATION_MODEL}")
    print(f"[TTS] Tokenizer: {TOKENIZER_MODEL}")
    start = time.time()
    engine = HiggsAudioServeEngine(
        GENERATION_MODEL,
        TOKENIZER_MODEL,
        device=DEVICE,
    )
    print(f"[TTS] Model loaded in {time.time() - start:.1f}s")


@app.post("/tts")
def text_to_speech(req: TTSRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded yet")

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    messages = [
        Message(role="system", content="Generate audio following instruction."),
        Message(role="user", content=req.text),
    ]

    start = time.time()
    output = engine.generate(
        chat_ml_sample=ChatMLSample(messages=messages),
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
    )
    duration = time.time() - start

    if output.audio is None or len(output.audio) == 0:
        raise HTTPException(status_code=500, detail="TTS generated no audio")

    audio_np = np.array(output.audio, dtype="float32")
    sr = output.sampling_rate or 24000
    print(f"[TTS] Generated {len(audio_np)/sr:.1f}s audio in {duration:.1f}s")

    # Return as WAV
    buf = io.BytesIO()
    sf.write(buf, audio_np, sr, format="WAV")
    buf.seek(0)

    return StreamingResponse(buf, media_type="audio/wav")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": engine is not None}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("TTS_PORT", "8100"))
    uvicorn.run(app, host="0.0.0.0", port=port)
