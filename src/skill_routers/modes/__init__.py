"""Couplings: the base class with the application points, and the modes built on it."""
from .base import Coupling, Turn, SkillRequest, SkillResult
from .shadow import Shadow

MODES = {"shadow": Shadow}

__all__ = ["Coupling", "Turn", "SkillRequest", "SkillResult", "Shadow", "MODES"]
