"""Configuração compartilhada do pytest. Permite importar `src.*` direto."""
import sys
from pathlib import Path

# Adiciona a raiz do projeto ao sys.path para que `from src...` funcione
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
