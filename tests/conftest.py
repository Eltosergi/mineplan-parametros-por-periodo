"""Hace importables `capacity_problem` (raiz del proyecto) y los modulos
`optimizer_*` (carpeta `optimizers/`) desde los tests de esta carpeta, sin
tener que repetir el path en cada archivo de test."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT, _ROOT / "optimizers"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
