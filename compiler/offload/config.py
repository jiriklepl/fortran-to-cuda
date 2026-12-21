"""Host thread settings for offloaded entries."""

from __future__ import annotations

from dataclasses import dataclass

# The threads of the host that an entry's workers share, where its caller names
# no number.
DEFAULT_HOST_THREADS = 4


@dataclass(frozen=True)
class OffloadConfig:
    host_threads: int = DEFAULT_HOST_THREADS

    def __post_init__(self) -> None:
        if type(self.host_threads) is not int or self.host_threads < 1:
            raise ValueError("Host thread budget must be positive")
