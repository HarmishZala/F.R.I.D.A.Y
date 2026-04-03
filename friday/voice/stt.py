import numpy as np
from faster_whisper import WhisperModel
from friday.config import config


class SpeechToText:
    """Transcribes audio to text using faster-whisper (CTranslate2)."""

    def __init__(self):
        self._model: WhisperModel | None = None

    def load(self):
        """Load the Whisper model. Call once at startup."""
        self._model = WhisperModel(
            config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio array to text.

        Args:
            audio: Float32 mono audio at the configured sample rate.

        Returns:
            Transcribed text string.
        """
        if self._model is None:
            raise RuntimeError("Whisper model not loaded. Call load() first.")

        if audio.size == 0:
            return ""

        segments, info = self._model.transcribe(
            audio,
            beam_size=5,
            language="en",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()
