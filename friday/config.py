import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_float(key: str, default: float = 0.0) -> float:
    return float(os.getenv(key, str(default)))


def _env_int(key: str, default: int = 0) -> int:
    return int(os.getenv(key, str(default)))


@dataclass(frozen=True)
class Config:
    # Identity
    assistant_name: str = field(default_factory=lambda: _env("ASSISTANT_NAME", "FRIDAY"))

    # Cloud LLM (Groq)
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    cloud_model: str = field(default_factory=lambda: _env("CLOUD_MODEL", "openai/gpt-oss-120b"))

    # Local LLM
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "mistral:7b"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))

    # Router
    local_model_max_tokens: int = field(default_factory=lambda: _env_int("LOCAL_MODEL_MAX_TOKENS", 50))

    # STT
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "large-v3-turbo"))
    whisper_device: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "cpu"))
    whisper_compute_type: str = field(default_factory=lambda: _env("WHISPER_COMPUTE_TYPE", "int8"))

    # TTS (Higgs Audio v2)
    higgs_audio_path: str = field(default_factory=lambda: _env("HIGGS_AUDIO_PATH", os.path.join(os.path.dirname(os.path.dirname(__file__)), "higgs-audio")))
    higgs_generation_model: str = field(default_factory=lambda: _env("HIGGS_GENERATION_MODEL", "bosonai/higgs-audio-v2-generation-3B-base"))
    higgs_tokenizer_model: str = field(default_factory=lambda: _env("HIGGS_TOKENIZER_MODEL", "bosonai/higgs-audio-v2-tokenizer"))
    higgs_device: str = field(default_factory=lambda: _env("HIGGS_DEVICE", "mps"))

    # Wake Word
    wake_word_threshold: float = field(default_factory=lambda: _env_float("WAKE_WORD_THRESHOLD", 0.5))

    # Audio
    sample_rate: int = field(default_factory=lambda: _env_int("SAMPLE_RATE", 16000))
    silence_threshold: float = field(default_factory=lambda: _env_float("SILENCE_THRESHOLD", 0.002))
    silence_duration: float = field(default_factory=lambda: _env_float("SILENCE_DURATION", 1.5))


config = Config()
