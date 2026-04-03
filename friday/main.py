import sys
import signal
from friday.config import config
from friday.voice.audio import AudioStream, record_until_silence
from friday.voice.wake_word import WakeWordDetector
from friday.voice.stt import SpeechToText
from friday.voice.tts import TextToSpeech
from friday.brain.router import LLMRouter


class Friday:
    """Main orchestrator for the FRIDAY voice assistant."""

    def __init__(self):
        self.audio_stream = AudioStream()
        self.wake_word = WakeWordDetector()
        self.stt = SpeechToText()
        self.tts = TextToSpeech()
        self.llm = LLMRouter()
        self._running = False

    def startup(self):
        """Load all models and initialize components."""
        name = config.assistant_name
        print(f"\n{'='*50}")
        print(f"  {name} — Personal AI Assistant")
        print(f"{'='*50}\n")

        print(f"[{name}] Loading wake word detector...")
        self.wake_word.load()

        print(f"[{name}] Loading speech-to-text (Whisper {config.whisper_model})...")
        self.stt.load()

        print(f"[{name}] Loading text-to-speech (Kokoro)...")
        self.tts.load()

        print(f"[{name}] Initializing LLM router...")
        self.llm.load()

        wake_phrase = self.wake_word.model_name.replace("_v0.1", "").replace("_", " ")
        print(f"\n[{name}] Ready. Say \"{wake_phrase}\" to activate.\n")
        self.tts.speak(f"{name} online. How can I help you?")

        # Start mic stream after greeting so TTS playback doesn't feed into wake word
        print(f"[{name}] Starting audio stream...")
        self.audio_stream.start()
        self.audio_stream.clear()

    def shutdown(self):
        """Clean up resources."""
        self._running = False
        self.audio_stream.stop()
        print(f"\n[{config.assistant_name}] Shutting down. Goodbye.")

    def run(self):
        """Main loop: wake word → listen → transcribe → think → speak."""
        self._running = True
        name = config.assistant_name

        # Handle Ctrl+C gracefully
        def handle_signal(sig, frame):
            self.shutdown()
            sys.exit(0)

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        while self._running:
            try:
                # Phase 1: Listen for wake word
                chunk = self.audio_stream.read(timeout=1.0)
                if chunk is None:
                    continue

                if not self.wake_word.detect(chunk):
                    continue

                # Wake word detected
                print(f"\n[{name}] Wake word detected! Listening...")
                self.audio_stream.clear()

                # Phase 2: Record user speech until silence
                audio = record_until_silence(self.audio_stream)
                if audio.size == 0:
                    print(f"[{name}] No speech detected.")
                    continue

                # Phase 3: Transcribe speech to text
                print(f"[{name}] Transcribing...")
                user_text = self.stt.transcribe(audio)
                if not user_text:
                    print(f"[{name}] Could not understand audio.")
                    self.tts.speak("Sorry, I didn't catch that.")
                    continue

                print(f"[You] {user_text}")

                # Phase 4: Get LLM response
                print(f"[{name}] Thinking...")
                response = self.llm.query(user_text)
                print(f"[{name}] {response}")

                # Phase 5: Speak the response
                self.tts.speak(response)

            except KeyboardInterrupt:
                self.shutdown()
                break
            except Exception as e:
                print(f"[{name}] Error: {e}")
                continue


def main():
    assistant = Friday()
    try:
        assistant.startup()
        assistant.run()
    except Exception as e:
        print(f"[FATAL] {e}")
        assistant.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    main()
