"""
audio_worker.py — VAD thread.

Owns the raw mic block queue. A single thread consumes blocks, does voice
activity detection, accumulates speech, and pushes finished turns onto
`turn_queue` as numpy float32 arrays.

Turn boundary = END_OF_TURN_SILENCE_SECONDS of silence after speech.
Pre-roll = PRE_ROLL_SECONDS of audio kept before speech is detected, so
the first phoneme isn't clipped.

No barge-in state machine here. The coordinator decides what to do with a
turn (e.g. cancel current TTS). This module only detects "user finished
speaking".
"""
import queue
import threading
import time

import numpy as np

from config import (
    BLOCKSIZE,
    END_OF_TURN_SILENCE_SECONDS,
    MIN_ABS_THRESHOLD,
    MIN_SPEECH_SECONDS,
    NOISE_FLOOR_ALPHA,
    PRE_ROLL_SECONDS,
    RAW_QUEUE_BLOCKS,
    SAMPLE_RATE,
    SPEECH_MULTIPLIER,
)

class AudioWorker:
    def __init__(self, turn_queue: queue.Queue, on_status=None):
        self._raw_queue: queue.Queue = queue.Queue(maxsize=RAW_QUEUE_BLOCKS)
        self._turn_queue = turn_queue
        self._on_status = on_status or (lambda *a, **kw: None) #a=args, kw=kwargs

        self._noise_floor = 0.01
        self._pre_roll: list[np.ndarray] = []
        self._pre_roll_frames = int(PRE_ROLL_SECONDS * SAMPLE_RATE / BLOCKSIZE)

        self._recording = False
        self._speech_blocks = 0
        self._last_voice_time = 0.0
        self._buffer: list[np.ndarray] = []

        self._shutdown = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="audio-worker"
        )
        self._thread.start()

    #called from sounddevice library
    def feed(self, block: np.ndarray) -> None:
        #push raw block. Never blocks, drops if queue is full
        try:
            self._raw_queue.put_nowait(block)
        except queue.Full:
            pass

    #worker loop
    def _run(self) -> None:
        while not self._shutdown.is_set():
            try:
                block = self._raw_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            self._process(block)

    def _process(self, block: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(block ** 2)))
        now = time.monotonic()

        if not self._recording:
            self._noise_floor = (
                NOISE_FLOOR_ALPHA * self._noise_floor
                + (1.0 - NOISE_FLOOR_ALPHA) * rms
            )

        speech_thr = max(MIN_ABS_THRESHOLD, self._noise_floor * SPEECH_MULTIPLIER)
        is_speech = rms > speech_thr

        if is_speech:
            if not self._recording:
                self._recording = True
                self._speech_blocks = 0
                self._on_status("listening")
                for b in self._pre_roll:
                    self._buffer.append(b)
                self._pre_roll.clear()
            self._speech_blocks += 1
            self._last_voice_time = now
            self._buffer.append(block)
        else:
            if self._recording:
                self._buffer.append(block)
                silent_for = now - self._last_voice_time
                if silent_for > END_OF_TURN_SILENCE_SECONDS:
                    self._finish_turn()
            else:
                self._pre_roll.append(block)
                if len(self._pre_roll) > self._pre_roll_frames:
                    self._pre_roll.pop(0)

    def _finish_turn(self) -> None:
        speech_seconds = self._speech_blocks * (BLOCKSIZE / SAMPLE_RATE)
        self._recording = False
        self._buffer = []

        if speech_seconds < MIN_SPEECH_SECONDS:
            return

        audio = np.concatenate(self._collected, dtype=np.float32)
        self._collected = []
        try:
            self._turn_queue.put_nowait(audio)
        except queue.Full:
            pass
        self._on_status("turn_detected")
