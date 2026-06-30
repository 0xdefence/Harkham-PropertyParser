"""Pytest configuration: make `src/` importable so tests can `import schema`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
