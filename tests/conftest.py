"""Shared pytest fixtures for medwaste-assoc-mining tests."""
import sys
from pathlib import Path

# Add src to path so tests can import modules directly
src_path = str(Path(__file__).parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)
