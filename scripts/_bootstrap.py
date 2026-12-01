"""Make `import tcr` work when running scripts directly (python scripts/xx.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
