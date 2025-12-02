"""Minimal local replacement for `phi` package used by this repository.
This package provides a simplified Agent, Model and tool wrappers to enable
running the project with free and open-source models (transformers).
"""
from .agent import Agent
from .model import LocalModel
from .playground import Playground, serve_playground_app

__all__ = ["Agent", "LocalModel", "Playground", "serve_playground_app"]
