"""Hermes directory-plugin entry point delegating to the installed poppy-hermes package."""
from poppy_hermes import register

__all__ = ["register"]
