import io
import numpy as np
import sounddevice as sd
import requests
import soundfile as sf
from friday.config import config


class TextToSpeech:
    """TTS client that calls the remote Higgs Audio v2 server."""

    def __init__(self):
        self._server_url = None

    def load(self):
        """Verify the TTS server is reachable."""
        self._server_url = config.tts_server_url.rstrip("/")
        try:
            r = requests.get(f"{self._server_url}/health", timeout=5)
            r.raise_for_status()
            health = r.json()
            if health.get("model_loaded"):
                print(f"[TTS] Connected to Higgs Audio server at {self._server_url}")
            else:
                print(f"[TTS] Server reachable but model still loading...")
        except Exception as e:
            print(f"[TTS] WARNING: Cannot reach TTS server at {self._server_url}: {e}")
            print(f"[TTS] Speech output will fail until server is available.")

    def speak(self, text: str):
        """Send text to TTS server and play the returned audio."""
        if not text.strip():
            return

        try:
            r = requests.post(
                f"{self._server_url}/tts",
                json={"text": text},
                timeout=30,
            )
            r.raise_for_status()

            audio_data, sr = sf.read(io.BytesIO(r.content))
            audio_np = audio_data.astype(np.float32)
            sd.play(audio_np, samplerate=sr)
            sd.wait()

        except Exception as e:
            print(f"[TTS] Error: {e}")

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Convert text to audio array without playing."""
        if not text.strip():
            return np.array([], dtype="float32"), 24000

        try:
            r = requests.post(
                f"{self._server_url}/tts",
                json={"text": text},
                timeout=30,
            )
            r.raise_for_status()

            audio_data, sr = sf.read(io.BytesIO(r.content))
            return audio_data.astype(np.float32), sr
        except Exception as e:
            print(f"[TTS] Error: {e}")
            return np.array([], dtype="float32"), 24000
