"""Generalized Frequency Hough searches for dispersed radio bursts."""

from .pipeline import Config, analyze_frb, search_spectrum

__all__ = ["Config", "analyze_frb", "search_spectrum"]
