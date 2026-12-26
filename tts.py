"""
tts.py — Kokoro synthesis + sounddevice playback, with cancellation.

Threads owned here:
  _synth_worker    : pops sentences from speech_queue, synthesises to audio,
                     pushes (audio, sr, text) onto audio_queue.
  _playback_worker : pops audio, plays it, polls a cancel flag every
                     20 ms. The ONLY place sd.play / sd.stop are called.

Public API (all thread-safe):
  SpeechPipeline(kokoro, on_speaking_start, on_speaking_end)
  .speak(sentence, turn_id)   — enqueue a sentence for a turn
  .finish_turn(turn_id)       — enqueue EndOfTurn sentinel for a turn
  .cancel(turn_id)            — drop everything queued for turn_id and
                                stop current playback
  .is_speaking()              — True while audio is playing
  .shutdown()                 — stop threads
"""
import queue
import threading
import time
from encodings import search_function

import numpy as np
import sounddevice as sd

from config import (
    AUDIO_QUEUE_SIZE,
    FILLERS,
    VOICE,
    PLAYBACK_POLL_SECONDS,
    SPEECH_QUEUE_SIZE,
    TTS_LANGUAGE,
    TTS_SPEED,
)

class SpeechPipeline:
    def __init__(self, kokoro, on_speaking_start=None, on_speaking_end=None):
        self._kokoro = kokoro
        self._on_speaking_start = on_speaking_start or (lambda: None)
        self._on_speaking_end = on_speaking_end or (lambda: None)

        self._speech_queue: queue.Queue = queue.Queue(maxsize=SPEECH_QUEUE_SIZE)
        self._audio_queue: queue.Queue = queue.Queue(maxsize=AUDIO_QUEUE_SIZE)

        self._active_turn: int | None = None
        self._cancel_event: threading.Event()
        self._speaking = False
        self._shutdown = threading.Event()

        #pre-render fillers once so "hmm" plays instantly.
        self._filler_audio = self._prerender_fillers()

        self._synth_thread = threading.Thread(
            target=self._synth_worker, daemon=True, name="tts-synth"
        )
        self._playback_thread = threading.Thread(
            target=self._playback_worker, daemon=True, name="tts-playback"
        )
        self._synth_thread.start()
        self._playback_thread.start()

    def speak(self, sentence: str, turn_id: int) -> None:
        self._active_turn = turn_id
        self._speech_queue.put(("sentence", sentence, turn_id))

    def finish_turn(self, turn_id: int) -> None:
        self._speech_queue.put(("end", None, turn_id))

    def cancel(self, turn_id: int) -> None:
        self._cancel_event.set()

    def is_speaking(self) -> bool:
        return self._speaking

    def shutdown(self) -> None:
        self._shutdown.set()
        self._cancel_event.set()
        #unblock workers
        for q in (self._speech_queue, self._audio_queue):
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    #fillers
    def _prerender_fillers(self):
        clips = []
        for phrase in FILLERS:
            try:
                audio, sr = self._kokoro.create(
                    phrase, voice=VOICE, speed=TTS_SPEED, lang=TTS_LANGUAGE
                )
                clips.append((phrase, audio, sr))
            except Exception:
                pass
        return clips

    def play_filler(self, turn_id: int) -> None:
        if not self._filler_audio or self.is_speaking():
            return
        phrase, audio, sr = self._filler_audio[0]
        try:
            self._audio_queue.put_nowait(("filler", audio, sr, phrase, turn_id))
        except queue.Full:
            pass

    def _synth_worker(self) -> None:
        while not self._shutdown.is_set():
            item = self._speech_queue.get()
            if item is None:
                break
            kind, sentence, turn_id = item

            if turn_id != self._active_turn:
                continue

            if kind == "end":
                self._enqueue_audio(("end", None, None, None, turn_id))
                continue

            try:
                audio, sr = self._kokoro.create(
                    sentence, voice=VOICE, speed=TTS_SPEED, lang=TTS_LANGUAGE
                )
            except Exception as e:
                print(f"[tts] could not synth: {e}")
                continue

            if turn_id != self._active_turn:
                continue
            self._enqueue_audio(("sentence", audio, sr, sentence, turn_id))

    def _enqueue_audio(self, item) -> None:
        while not self._shutdown.is_set():
            try:
                self._audio_queue.put(item, timeout=0.2)
                return
            except queue.Full:
                if self._cancel_event.is_set():
                    #cancelled mid-block: drop it and move on.
                    return

    #playback worker
    def _playback_worker(self) -> None:
        while not self._shutdown.is_set():
            item = self._audio_queue.get()
            if item is None:
                break

            kind, audio, sr, text, turn_id = item
            if kind == "end":
                continue

            if turn_id != self._active_turn or self._cancel_event.is_set():
                continue

            duration = len(audio)/sr
            self._speaking = True
            self._on_speaking_start(duration, text)

            try:
                sd.play(audio, sr)
                deadline = time.monotonic() + duration
                while time.monotonic() < deadline:
                    if self._cancel_event.is_set() or turn_id != self._active_turn:
                        sd.stop()
                        break
                    time.sleep(PLAYBACK_POLL_SECONDS)
                else:
                    sd.wait()
            except Exception as e:
                print(f"[tts] could not synth: {e}")
            finally:
                self._speaking = False
                self._cancel_event.clear()

            if not self._audio_queue.qsize() and not self._speaking:
                self._on_speaking_end()
