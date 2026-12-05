"""Pinned source repositories, kept in a cache that outlives a run.

Worker nodes reach the internet slowly and unreliably. A run therefore does not
clone its inputs from upstream: each repository is kept in the cache as a bare
copy, fetched from upstream only when it lacks the pinned commit, and the run
clones from that copy, which needs no network. Fetches that fail or stall are
retried. ``run_on_node.sh`` fills the cache on the submitting host before the
job starts, where it can; this module's command line does that.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import tomllib

ATTEMPTS = 5
# Seconds to wait before each further attempt of a fetch.
BACKOFF = (10, 30, 60, 120)
# A transfer that stays below LOW_SPEED_BYTES a second for LOW_SPEED_SECONDS is abandoned and tried again.
LOW_SPEED_BYTES = 1000
LOW_SPEED_SECONDS = 60
# Branches and tags: the commits a pin can name. GitHub's pull-request refs and the like stay upstream.
REFS = ("+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*")


def _git(*argv: str | Path, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_HTTP_LOW_SPEED_LIMIT=str(LOW_SPEED_BYTES),
               GIT_HTTP_LOW_SPEED_TIME=str(LOW_SPEED_SECONDS))
    output = subprocess.DEVNULL if quiet else None
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *map(str, argv)], check=check, env=env,
                          stdout=output, stderr=output)


def _retried(action: str, argv: Sequence[str | Path], undo: Path | None = None) -> None:
    """Run the network command ``argv``, again after a pause each time it fails; ``undo`` is what a failure leaves."""
    for attempt in range(ATTEMPTS):
        if _git(*argv, check=False).returncode == 0:
            return
        if undo is not None:
            shutil.rmtree(undo, ignore_errors=True)
        if attempt + 1 < ATTEMPTS:
            pause = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            print(f"{action} failed; trying again in {pause} s ({attempt + 2} of {ATTEMPTS})", flush=True)
            time.sleep(pause)
    raise RuntimeError(f"{action} failed {ATTEMPTS} times")


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold ``path`` against jobs of other nodes that share the cache."""
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _holds(path: Path, revision: str) -> bool:
    return _git("-C", path, "cat-file", "-e", f"{revision}^{{commit}}", check=False, quiet=True).returncode == 0


def repository(cache: Path, url: str, revision: str) -> Path:
    """The cache's copy of ``url``, holding ``revision``; it is fetched from ``url`` only when it does not."""
    path = cache / "git" / re.sub(r"[^A-Za-z0-9._-]+", "-", url.split("://", 1)[-1]).strip("-.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path.with_name(path.name + ".lock")):
        if _holds(path, revision):
            return path
        _git("init", "--quiet", "--bare", path)
        print(f"Fetching {url} into the source cache {path}", flush=True)
        _retried(f"Fetching {url}", ["-C", path, "fetch", "--quiet", "--no-tags", "--", url, *REFS])
        if not _holds(path, revision):
            # A commit on no branch or tag: hosts such as GitHub hand it out by name.
            _retried(f"Fetching {revision} from {url}", ["-C", path, "fetch", "--quiet", "--", url, revision])
        if not _holds(path, revision):
            raise ValueError(f"{url} has no commit {revision}")
    return path


def checkout(url: str, revision: str, destination: Path, cache: Path | None) -> None:
    """Check ``revision`` of ``url`` out at ``destination``, through ``cache`` if one is given.

    The checkout's ``origin`` is ``url`` either way, so what it records names upstream, not the cache.
    """
    if cache is None:
        _retried(f"Cloning {url}", ["clone", "--quiet", "--no-checkout", "--", url, destination], undo=destination)
    else:
        _git("clone", "--quiet", "--no-checkout", "--", repository(cache, url, revision), destination)
        _git("-C", destination, "remote", "set-url", "origin", url)
    _git("-C", destination, "checkout", "--quiet", "--detach", revision)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fill the source cache with the pinned inputs of a description.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("description", type=Path, help="A description whose [inputs] name url and revision")
    parser.add_argument("names", nargs="+", help="The inputs to cache")
    args = parser.parse_args(argv)
    pins = tomllib.loads(args.description.read_text(encoding="utf-8"))["inputs"]
    for name in args.names:
        print("Source cache:", name, repository(args.cache, pins[name]["url"], pins[name]["revision"]), flush=True)


if __name__ == "__main__":
    main()
