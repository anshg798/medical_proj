"""Shared pytest fixtures / module loading for the platform tests.

Each service lives in its own ``main.py``; we load them under distinct module
names so the importable core algorithms can be tested directly.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVICES = ROOT / "services"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load each service's core module under a unique name.
survival_main = _load("survival_main", SERVICES / "survival" / "main.py")
risk_main = _load("risk_main", SERVICES / "risk_scoring" / "main.py")
nlp_main = _load("nlp_main", SERVICES / "nlp" / "main.py")
