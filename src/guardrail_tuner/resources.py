"""Locate the trusted distribution, never a checkout in the caller's working directory."""

import importlib
import sys
from pathlib import Path
from types import ModuleType


class UsageError(ValueError):
    """A static instruction safe to display to the caller."""


def root() -> Path:
    package = Path(__file__).resolve().parent
    bundled = package / "_runtime"
    if bundled.is_dir():
        return bundled
    if package.parent.name == "src" and (package.parents[1] / "tools/benchmark.py").is_file():
        return package.parents[1]
    raise RuntimeError("Incomplete guardrail-tuner distribution")


def module(name: str) -> ModuleType:
    # The standalone runner uses sibling packages with absolute imports.
    directory = root()
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return importlib.import_module("u1_benchmark." + name)
