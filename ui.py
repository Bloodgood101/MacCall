#using tkinter to make an avatar that animates
import os
import queue
import threading
import tkinter as tk
from PIL import Image, ImageTk

from config import (
    AVATAR_DIR,
    AVATAR_FRAME_MS,
    AVATAR_SIZE,
    CASTING_FRAME_MS #size of avatar when being cast into a window
)

class UIbridge:
    #sets all necessary animations for Mac
    def __init__(self, ui: "Macintosh"):
        self._ui = ui
        self._root = ui.root

    def set_state(self, state: str) -> None:
        #sets which animation to use
        self._root.after(0, self._ui.update_avatar, state)

    def set_status(self, text: str, colour: str = "#00ffff") -> None:
        self._root.after(0, self._ui.update_status, text, colour)

    def set_transcript(self, text: str) -> None:
        self._root.after(0, self._ui.update_transcript, text)

    def start_talking_segment(self, audio_seconds: float, frame_count: int) -> None:
        self._root.after(0, self._ui.update_talking_segment, audio_seconds, frame_count)

    def reset_talking_speed(self) -> None:
        self._root.after(0, self._ui.reset_talking_speed)

class MacintoshUI:
    def __init__(self, root: tk.Tk) -> None:
        #create the Tkinter window to show Mac
        self.root = root
        self.root.title("Macintosh")
        self.root.geometry("400x600")
        self.root.configure(bg="#0a0a0f")
        self.root.resizable(False, False)

        self.canvas = tk.Canvas(
            self.root, width=400, height=400, bg="#0a0a0f", highlightthickness=0
        )
        self.canvas.pack(pady=20)

        self.frames: dict[str, list[ImageTk.PhotoImage]] = {}
        self.frame_index: dict[str, int] = {}
        self.current_state = "waiting"
        self._anim_job: str | None = None
        self.avatar_display: int | None = None

        #these three are the different states/animations for Mac
        self.state_delay = {
            "waiting": AVATAR_FRAME_MS,
            "talking": AVATAR_FRAME_MS,
            "casting": CASTING_FRAME_MS,
        }

        #lazy load for efficiency
        self._ensure_state_loaded("waiting")
        first = self.frames["waiting"][0] if self.frames["waiting"] else None
        self.avatar_display = self.canvas.create_image(200, 200, image=first)

        self._animate()

        self.status_label = tk.Label(
            root, text="ready", bg="#0a0a0f", fg="#00ffff",
            font=("courier", 15, "bold"),
        )
        self.status_label.pack(pady=5)

        self.transcript_label = tk.Label(
            root, text="...", bg="#8888aa", fg="#0a0a0f",
            font=("courier", 11), wraplength=350,
        )
        self.transcript_label.pack(pady=10)

    #this is for loading the gif/animation
    def _ensure_state_loaded(self, state: str) -> None:
        if state in self.frames:
            return
        path = os.path.join(AVATAR_DIR, f"Macintosh_{state}.gif")
        self.frames[state] = self._load_gif_frames(path)
        self.frame_index[state] = 0

    def _load_gif_frames(self, path: str) -> list[ImageTk.PhotoImage]:
        try:
            img = Image.open(path)
            frames: list[ImageTk.PhotoImage] = []
            try:
                while True:
                    frame = img.convert("RGBA").resize(
                        AVATAR_SIZE, Image.Resampling.LANCZOS
                    )
                    frames.append(ImageTk.PhotoImage(frame))
                    img.seek(img.tell() + 1)
            except EOFError:
                pass
            return frames
        except Exception as e:
            print(f"[ui] avatar load error for {path}: {e}")
            return []

    def _animate(self) -> None:
        frames = self.frames.get(self.current_state, [])
        if frames and self.avatar_display is not None:
            idx = self.frame_index[self.current_state] % len(frames)
            self.canvas.itemconfig(self.avatar_display, image=frames[idx])
            self.frame_index[self.current_state] = (idx + 1) % len(frames)
        delay = self.state_delay.get(self.current_state, AVATAR_FRAME_MS)
        self._anim_job = self.root.after(delay, self._animate)

    def update_avatar(self, state: str) -> None:
        if state == self.current_state:
            return
        self._ensure_state_loaded(state)
        if self.frames.get(state):
            self.current_state = state
            self.frame_index[state] = 0

    def start_talking_segment(self, audio_seconds: float, frame_count: int) -> None:
        if frame_count <= 0 or audio_seconds <= 0:
            return
        delay_ms = int((audio_seconds / frame_count) * 1000)
        delay_ms = max(60, min(delay_ms, 2000))
        self.state_delay["talking"] = delay_ms
        self.frame_index["talking"] = 0
        self.current_state = "talking"

    def reset_talking_speed(self) -> None:
        self.state_delay["talking"] = AVATAR_FRAME_MS

    def update_status(self, text: str, colour: str = "#00ffff") -> None:
        self.status_label.config(text=text, fg=colour)

    def update_transcript(self, text: str) -> None:
        self.transcript_label.config(text=text)
