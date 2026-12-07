"""Publish a completed file without ever removing the last good checkpoint."""
from pathlib import Path
import time


def publish(source: Path, target: Path) -> None:
    # An open reader on Windows can briefly block replacement even after
    # torch.save has closed the temporary file. Never fall back to unlink/copy.
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4):
        try:
            source.replace(target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    source.replace(target)  # A persistent refusal must stop the update.
