# Makes the repo root importable for the tests (compmech package + CLI scripts).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
