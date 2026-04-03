import sys
import numpy as np
import sounddevice as sd
from friday.config import config

# Add higgs-audio to path
sys.path.insert(0, str(config.higgs_audio_path))

HIGGS_SAMPLE_RATE = 24000


class TextToSpeech:
    """Converts text to speech using Higgs Audio v2."""

    def __init__(self):
        self._engine = None

    def load(self):
        """Load the Higgs Audio TTS engine. Call once at startup."""
        from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine

        self._engine = HiggsAudioServeEngine(
            config.higgs_generation_model,
            config.higgs_tokenizer_model,
            device=config.higgs_device,
        )

    def speak(self, text: str):
        """Convert text to audio and play it through speakers."""
        if self._engine is None:
            raise RuntimeError("TTS engine not loaded. Call load() first.")

        if not text.strip():
            return

        from boson_multimodal.data_types import ChatMLSample, Message

        messages = [
            Message(role="system", content="Generate audio following instruction."),
            Message(role="user", content=text),
        ]

        output = self._engine.generate(
            chat_ml_sample=ChatMLSample(messages=messages),
            max_new_tokens=2048,
            temperature=0.3,
            top_p=0.95,
            top_k=50,
        )

        if output.audio is not None and len(output.audio) > 0:
            audio_np = np.array(output.audio, dtype="float32")
            sd.play(audio_np, samplerate=output.sampling_rate or HIGGS_SAMPLE_RATE)
            sd.wait()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Convert text to audio array without playing.

        Returns:
            Tuple of (float32 numpy array, sample_rate).
        """
        if self._engine is None:
            raise RuntimeError("TTS engine not loaded. Call load() first.")

        if not text.strip():
            return np.array([], dtype="float32"), HIGGS_SAMPLE_RATE

        from boson_multimodal.data_types import ChatMLSample, Message

        messages = [
            Message(role="system", content="Generate audio following instruction."),
            Message(role="user", content=text),
        ]

        output = self._engine.generate(
            chat_ml_sample=ChatMLSample(messages=messages),
            max_new_tokens=2048,
            temperature=0.3,
            top_p=0.95,
            top_k=50,
        )

        audio_np = np.array(output.audio, dtype="float32") if output.audio is not None else np.array([], dtype="float32")
        sr = output.sampling_rate or HIGGS_SAMPLE_RATE
        return audio_np, sr
