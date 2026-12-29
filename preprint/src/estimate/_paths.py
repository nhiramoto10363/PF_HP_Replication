# -*- coding: utf-8 -*-
"""Small helper shared by the estimate scripts: puts src/ on the import path.

A bare `import _paths` at the top of each run_*.py is enough to make
system_models, PF, search and plots importable.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]   # .../src
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
