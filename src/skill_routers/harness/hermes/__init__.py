"""Hermes Agent adapter. Hermes calls ``register(ctx)`` (entry point ``hermes_agent.plugins``)."""
from .adapter import register

__all__ = ["register"]
