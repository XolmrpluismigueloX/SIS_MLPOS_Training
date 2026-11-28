"""Punto de entrada unico para la CLI de sis-mlops."""

from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar `python main.py ...` sin instalar el paquete previamente.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sis_mlops.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
