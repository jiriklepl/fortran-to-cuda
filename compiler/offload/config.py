"""Shared graph execution configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OffloadConfig:
    host_threads: int = 4

    def __post_init__(self) -> None:
        if type(self.host_threads) is not int or self.host_threads < 1:
            raise ValueError("Host thread budget must be positive")
