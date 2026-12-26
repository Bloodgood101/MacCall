#whisper transcription over numpy arrays, changes my speech to text for the model
import threading
import numpy as np
from faster_whisper import WhisperModel
from rfc3986.abnf_regexp import segments

from config import SAMPLE_RATE, WHISPER_BEAM_SIZE, WHISPER_MODEL

class Transcriber:
    def __init__(self, model_name: str = WHISPER_MODEL) -> None:
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray) -> str:
        if audio is None or audio.size == 0:
            return ""
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        with self._lock:
            segments, _ = self.model.transcribe(
                audio,
                beam_size=WHISPER_BEAM_SIZE,
                language="en",
                condition_on_previous_text=False,
            )
            return " ".join(s.text for s in segments).strip()
