#fetching for long term memory from JSON and system prompt
import datetime
import os
import threading

from config import (
    BEGINNER_PROMPT,
    FRIENDSHIP_FILE,
    MEMORY_INJECT_MAX_CHARS,
)

#Cached context loader
_context_cache: dict[str, tuple[float, str]] = {}
_context_cache_lock: threading.Lock = threading.Lock()
#this reads the necessary friendship files
def _read_cached(path: str) -> str | None:
    try:
        mtime = os.path.getmtime(path)
    except os.error:
        return None

    with _context_cache_lock:
        hit = _context_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        return None

    with _context_cache_lock:
        _context_cache[path] = (mtime, content)
    return content
#loads the FRIENDSHIP_FILE into the LLM so it understands context
def load_context() -> str:
    content = _read_cached(os.path.join(FRIENDSHIP_FILE))
    if content is None:
        return
    content = content.strip()
    if len(content) >= MEMORY_INJECT_MAX_CHARS:
        content = "… (older notes truncated)\n" + content[-MEMORY_INJECT_MAX_CHARS:]
    return content
#if there is no context then rebuild using the base prompt
def build_system_prompt() -> str:
    context = load_context()
    if not context:
        return FALLBACK_PROMPT + VOICE_STYLE_RULES
    return (
        "You are Macintosh. Use the following identity and memory files to guide "
        "your personality, preferences, and relationship with the user. "
        "Be human, natural, concise, and an equal partner.\n\n"
        f"{context}"
    )

class FriendshipMemory:
    #Append-only journal that stores facts and information for Mac
    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(FRIENDSHIP_FILE)
        self.lock = threading.Lock()
        self._ensure()

    def _ensure(self) -> None:
        if os.path.exists(self.path):
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(
                    "# Friendship Journal\n\n"
                    "A living record of Josh & Macintosh: facts, preferences, "
                    "running jokes, and shared memories. Written to automatically "
                    "after meaningful exchanges; read at the start of every "
                    "conversation.\n\n"
                    "## What Macintosh knows\n"
                )
        except Exception as e:
            print(f"[friendship] could not create journal: {e}")
    #read memory for context 
    def read(self) -> str:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return ""
    #append simplified facts to memory
    def append_bullets(self, bullets: list[str]) -> None:
        bullets = [b.strip() for b in bullets if b.strip()]
        if not bullets:
            return
        with self.lock:
            try:
                stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(f"\n### {stamp}\n")
                    for b in bullets:
                        f.write(f"- {b}\n")
            except Exception as e:
                print(f"[friendship] could not append: {e}")
