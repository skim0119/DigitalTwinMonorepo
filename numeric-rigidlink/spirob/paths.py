from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
CONFIGS = ROOT / "configs"
OUTPUT = ROOT.parent / "data" / "numerical" / "rigidlink"
