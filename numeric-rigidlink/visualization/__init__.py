"""Keep the original interactive imports working in the monorepo."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2] / "digital-twin" / "viewer"))
