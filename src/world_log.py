"""Track the current room visit from VRChat's local desktop client log."""

from __future__ import annotations

import re
from dataclasses import dataclass
from os import fstat
from pathlib import Path


ROOM_JOIN = re.compile(r"Joining (wrld_[0-9a-f-]+):\S+", re.IGNORECASE)


@dataclass(frozen=True)
class WorldState:
    epoch: int = 0
    state: str = "unknown"
    id: str | None = None
    name: str | None = None


class WorldLog:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or Path.home() / "AppData/LocalLow/VRChat/VRChat"
        self.current = WorldState()
        self._path: Path | None = None
        self._identity: tuple[int, int] | None = None
        self._offset = 0
        self._pending_id: str | None = None
        self._pending_name: str | None = None

    def _transition(self, state: str, world_id: str | None = None, name: str | None = None) -> None:
        self.current = WorldState(self.current.epoch + 1, state, world_id, name)

    def _clear(self, state: str) -> None:
        self._pending_id = None
        self._pending_name = None
        if self.current.state != state:
            self._transition(state)

    def _line(self, line: bytes) -> None:
        _, tag, message = line.partition(b"[Behaviour] ")
        if not tag:
            return
        message = message.decode("utf-8", errors="replace").strip()
        if message.startswith("Destination set: wrld_") or message == "OnLeftRoom" or message.startswith("OnDisconnected:"):
            self._clear("loading")
        elif message.startswith("Entering Room:"):
            self._clear("loading")
            self._pending_name = message.removeprefix("Entering Room:").strip() or None
        elif join := ROOM_JOIN.fullmatch(message):
            if self.current.state != "loading":
                self._clear("loading")
            self._pending_id = join[1].lower()
        elif message == "Finished entering world." and self._pending_id:
            self._transition("active", self._pending_id, self._pending_name)
            self._pending_id = self._pending_name = None

    def refresh(self) -> WorldState:
        """Read appended complete lines. Call from under the mapper's lock."""
        try:
            path = max(self.directory.glob("output_log_????-??-??_??-??-??.txt"), default=None)
            if path is None or (self._path is not None and path < self._path):
                self._clear("unknown")
                self._identity = None
                return self.current

            with path.open("rb") as log:
                stat = fstat(log.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if path != self._path or identity != self._identity or stat.st_size < self._offset:
                    self._clear("unknown")
                    self._path, self._identity, self._offset = path, identity, 0
                log.seek(self._offset)
                for line in log:
                    if not line.endswith(b"\n"):
                        break
                    self._offset += len(line)
                    self._line(line)
        except OSError:
            self._clear("unknown")
            self._identity = None
        return self.current
