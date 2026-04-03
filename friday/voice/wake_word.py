import numpy as np
from openwakeword.model import Model
from friday.config import config

# Pre-trained models available in OpenWakeWord.
# "friday" doesn't exist yet — use "hey_jarvis" as the default until
# a custom wake word model is trained.
DEFAULT_WAKE_MODEL = "hey_jarvis_v0.1"


class WakeWordDetector:
    """Listens for the assistant's wake word using OpenWakeWord."""

    def __init__(self, threshold: float | None = None, model_name: str | None = None):
        self.threshold = threshold or config.wake_word_threshold
        self.model_name = model_name or DEFAULT_WAKE_MODEL
        self._model: Model | None = None

    def load(self):
        """Load the wake word model. Call once at startup."""
        self._model = Model(
            wakeword_models=[self.model_name],
            inference_framework="onnx",
        )

    def detect(self, audio_chunk: np.ndarray) -> bool:
        """Check if the wake word is in this audio chunk.

        Args:
            audio_chunk: Audio data as float32, mono, at the configured sample rate.

        Returns:
            True if wake word detected above threshold.
        """
        if self._model is None:
            raise RuntimeError("Wake word model not loaded. Call load() first.")

        # OpenWakeWord expects flat int16 PCM
        flat = audio_chunk.flatten()
        if flat.dtype == np.float32:
            audio_int16 = (flat * 32767).astype(np.int16)
        else:
            audio_int16 = flat

        self._model.predict(audio_int16)

        for name, scores in self._model.prediction_buffer.items():
            if scores:
                score = scores[-1]
                if score > 0.1:  # Log anything remotely close
                    print(f"[WakeWord] {name}: {score:.3f} (threshold: {self.threshold})")
                if score > self.threshold:
                    self._model.reset()
                    return True

        return False

    def reset(self):
        """Reset the detection buffer."""
        if self._model:
            self._model.reset()
