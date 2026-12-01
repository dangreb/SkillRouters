"""Directory-plugin wrapper for development: loads the skill_routers package (installed, or from ../../src)."""
import sys
from pathlib import Path

try:
    from skill_routers.harness.hermes import register  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from skill_routers.harness.hermes import register  # noqa: F401
