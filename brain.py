#Ollama streaming, sentence splitting, TTS cleanup
#Pure text-in / text-out. No threads owned here: `stream_reply` returns an iterator; the caller iterates on its own thread.
#`stream_reply` takes a `turn` (duck-typed: has `.cancelled`). If cancelled mid-stream it stops and raises CancelError.
import re
import ollama
from config import MIN_SENTENCE_CHARS, MODEL_NAME, NUM_CTX, THINK
from events import CancelError

def clean_for_speech(text: str) -> str:
    #cleans text for readability for model
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*[-\u2022]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def drain_sentences(buffer: str, final: bool = False):
    #Pull complete sentences out of a streaming text buffer.
    #Returns (sentences, leftover). Short fragments stay in leftover until more text arrives, so TTS never gets fed "Hi." as a standalone sentence.
    #Split on sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?])\s+", buffer)
    leftover = "" if final else parts.pop()
    sentences: list[str] = []
    carry = ""
    for p in parts:
        p = f"{carry} {p}".strip() if carry else p.strip()
        carry = ""
        if not p:
            continue
        if len(p) < MIN_SENTENCE_CHARS:
            carry = p
        else:
            sentences.append(p)
    if carry:
        if final:
            sentences.append(carry)
        else:
            leftover = f"{carry} {leftover}"
    return sentences, leftover

def stream_reply(messages: list[dict], turn=None):
    #Yield text pieces from Ollama as they arrive
    stream = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
        think=THINK,
        options={"NUM_CTX": NUM_CTX},
    )
    try:
        for chunk in stream:
            if turn is not None and turn.cancelled:
                raise CancelError()
            piece = chunk["message"]["content"] or ""
            if piece:
                yield piece
    finally:
        close=getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception as e:
                pass

def sentence_stream(pieces, turn=None):
    buffer = ""
    for piece in pieces:
        if turn is not None and turn.cancelled:
            raise CancelError()
        buffer += piece
        sentences, buffer = drain_sentences(buffer, final=False)
        for s in sentences:
            yield s
    if buffer.strip():
        sentences, _ = drain_sentences(buffer, final=True)
        for s in sentences:
            yield s