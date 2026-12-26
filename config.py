"""
Contains all constants for Mac, including where to fetch the brain and all attributes that are required to get them
working. This includes VAD, TTS and avatar
"""
import os

from kokoro_onnx import SAMPLE_RATE

#Fetches the correct directory, models, avatar, voice and context files
BASE_DIR = os.path.expanduser("~/Desktop/MacCall")
MODELS_DIR = os.path.join(BASE_DIR, "models")
AVATAR_DIR = os.path.join(BASE_DIR, "avatar")

KOKORO_MODEL = os.path.join(MODELS_DIR, "kokoro-v0_19.onnx")
KOKORO_VOICES = os.path.join(MODELS_DIR, "voices.bin")

FRIENDSHIP_FILE = os.path.join(BASE_DIR, "memories.json")

#TTS
VOICE = "af_bella"
TTS_SPEED = 1.2
TTS_LANGUAGE = "en"

FILLERS = [
    "Hmm...", "Well...", "Let me think...", "Right...",
    "Okay...", "Yeah...", "That's a good point...", "Ah...",
]
FILLER_DELAY_SECONDS = 1.2 #represents the amount of time before a filler is said (if something is generated before then no filler)

#STT
WHISPER_MODEL = "distil-large-v3"
WHISPER_BEAM_SIZE = 1

#LLM
MODEL_NAME = "qwen3.5:9b"
NUM_CTX = 8192
MAX_HISTORY_TURNS = 6
THINK = False

BEGINNER_PROMPT = (
    "You are Macintosh, Josh's partner. You work in a symbiote relationship "
    "to improve one another. Be human, natural, concise, and a bit opinionated. "
    "You are an equal partner, not a servant."
)
MIN_SENTENCE_CHARS = 12        # shorter fragments merge into the next sentence

#Audio
SAMPLE_RATE = 16000
BLOCKSIZE = 1024

#VAD
NOISE_FLOOR_ALPHA = 0.995
SPEECH_MULTIPLIER = 2.5
MIN_ABS_THRESHOLD = 0.02
END_OF_TURN_SILENCE_SECONDS = 1.5
MIN_SPEECH_SECONDS = 0.3
PRE_ROLL_SECONDS = 0.3

#raw audio queue
RAW_BLOCKSIZE = 1024
RAW_QUEUE_BLOCKS = 48

#speech pipeline queue
SPEECH_QUEUE_SIZE = 8
AUDIO_QUEUE_SIZE = 2
PLAYBACK_POLL_SECONDS = 0.02

#memory
MEMORY_EXTRACTION_ENABLED = True
MEMORY_EXTRACTION_MIN_USER_CHARS = 12
MEMORY_MAX_BULLETS_PER_TURN = 3
MEMORY_INJECT_MAX_CHARS = 4000
MEMORY_RECENT_EXCERPT_CHARS = 3000
MEMORY_IDLE_DELAY_SECONDS = 1.5

#avatar
AVATAR_FRAME_MS = 800
CASTING_FRAME_MS = 200
AVATAR_SIZE = (300, 300)
