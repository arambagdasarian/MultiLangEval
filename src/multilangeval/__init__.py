"""Round-trip translation vs. AI-text detection (STAT 236 project)."""

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

load_dotenv(ROOT / ".env")
