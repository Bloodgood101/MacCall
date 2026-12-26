#Minimal file that controls turns and who is talking, when to talk/stop
import threading

class Turn:
    #One conversational turn: identity + a cancel flag.
    __slots__ = ("id", "_event")

    def __init__(self, turn_id: int):
        self.id = turn_id
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def __repr__(self) -> str:
        return f"<Turn id={self.id} cancelled={self.cancelled}>"

class endTurn:
    __slots__ = ("turn_id",)

    def __init__(self, turn_id: int):
        self.turn_id = turn_id

    def __repr__(self) -> str:
        return f"<endTurn turn={self.turn_id}>"

class CancelError(Exception):
    """Raised when a stream notices turn.cancelled mid-generation."""