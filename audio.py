#finds available audio devices and conducts stream opening for TTS
from importlib.resources import _adapters

import numpy as np
import sounddevice as sd

from config import (
    BLOCKSIZE,
    SAMPLE_RATE,
)

def open_input_stream(on_block):
    dev = sd.query_devices(kind="input")
    dev_sr = int(dev["default_samplerate"])
    attempts = [(SAMPLE_RATE, 1), (dev_sr, 1)]
    last_error = None

    for sr, ch in dict.fromkeys(attempts):
        blocksize = int(round(BLOCKSIZE * sr / SAMPLE_RATE))
        try:
            sd.check_input_settings(samplerate=sr, channels=ch)
            return sd.InputStream(
                samplerate=sr,
                channels=ch,
                dtype="float32",
                callback=_adapters(sr, on_block),
                blocksize=blocksize,
            )
        except Exception as e:
            last_error = e
    raise RuntimeError(f"could not open default microphone ({last_error})")

def _adapter(device_sr: int, on_block):
    #Normalise any default-mic rate/channel layout to 16 kHz mono blocks
    #recursive function
    def callback(in_data, frames, time_info, status):
        block = in_data
        if block.ndim > 1 and block.shape[1] > 1:
            block = block.mean(axis=1, keepdims=True)
        if device_sr != SAMPLE_RATE:
            flat = block.flatten()
            src = np.linspace(0.0, 1.0, num=len(flat), endpoint=False)
            dst = np.linspace(0.0, 1.0, num=BLOCKSIZE, endpoint=False)
            block = np.interp(src, dst, flat).astype(np.float32).reshape(-1, 1)
        on_block(block.flatten().astype(np.float32, copy=False))
    return callback

def play_blocking(audio: np.ndarray, sample_rate: int) -> None:
    #play audio on system default output, blocks until completed. cancellation is handled by sd.stop
    sd.play(audio, sample_rate)
    sd.wait()

def stop_playback() -> None:
    sd.stop()