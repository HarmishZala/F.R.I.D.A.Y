import asyncio
import queue
import numpy as np
import sounddevice as sd
from friday.config import config


class AudioStream:
    """Captures audio from the microphone in a non-blocking stream."""

    def __init__(self, sample_rate: int | None = None, channels: int = 1, block_size: int = 1280):
        self.sample_rate = sample_rate or config.sample_rate
        self.channels = channels
        self.block_size = block_size
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status):
        if status:
            print(f"[Audio] {status}")
        self._queue.put(indata.copy())

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    async def read_async(self, timeout: float = 1.0) -> np.ndarray | None:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.read, timeout)

    def clear(self):
        while not self._queue.empty():
            self._queue.get_nowait()


def play_audio(audio: np.ndarray, sample_rate: int | None = None, blocking: bool = True):
    """Play audio array through speakers."""
    sr = sample_rate or config.sample_rate
    sd.play(audio, samplerate=sr)
    if blocking:
        sd.wait()


async def play_audio_async(audio: np.ndarray, sample_rate: int | None = None):
    """Play audio without blocking the event loop."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, play_audio, audio, sample_rate, True)


def record_until_silence(
    stream: AudioStream,
    silence_threshold: float | None = None,
    silence_duration: float | None = None,
    max_duration: float = 30.0,
) -> np.ndarray:
    """Record audio from stream until silence is detected.

    Returns the recorded audio as a numpy array.
    """
    threshold = silence_threshold or config.silence_threshold
    duration = silence_duration or config.silence_duration
    sr = stream.sample_rate

    chunks: list[np.ndarray] = []
    silent_samples = 0
    speech_detected = False
    required_silent_samples = int(duration * sr / stream.block_size)
    max_chunks = int(max_duration * sr / stream.block_size)

    print(f"[Audio] Recording... (silence threshold: {threshold}, need {required_silent_samples} silent chunks)")

    for i in range(max_chunks):
        chunk = stream.read(timeout=2.0)
        if chunk is None:
            break

        chunks.append(chunk)
        rms = np.sqrt(np.mean(chunk.flatten() ** 2))

        if i < 5 or i % 20 == 0:  # Log first few chunks and periodically
            print(f"[Audio] chunk {i}: rms={rms:.6f}")

        if rms < threshold:
            silent_samples += 1
        else:
            silent_samples = 0
            speech_detected = True

        # Only stop on silence if we've heard speech first
        if speech_detected and silent_samples >= required_silent_samples:
            break

    if not chunks:
        return np.array([], dtype="float32")

    total = np.concatenate(chunks).flatten()
    print(f"[Audio] Recorded {len(total)/sr:.1f}s ({len(chunks)} chunks, speech_detected={speech_detected})")
    return total


async def record_until_silence_async(
    stream: AudioStream,
    silence_threshold: float | None = None,
    silence_duration: float | None = None,
    max_duration: float = 30.0,
) -> np.ndarray:
    """Async wrapper for record_until_silence."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, record_until_silence, stream, silence_threshold, silence_duration, max_duration
    )
