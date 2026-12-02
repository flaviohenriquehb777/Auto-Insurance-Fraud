"""Lançador do app de triagem — `uv run streamlit run app.py` a partir da raiz.

O projeto instala `quilha` em modo editável pelo `uv sync`. A inclusão de `src/` no caminho
também mantém o lançador resiliente quando executado diretamente de um checkout.

Toda a lógica e as telas moram em `src/quilha/app.py`; aqui não há regra de negócio nenhuma.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `Path(__file__).parent` é a raiz do projeto (este arquivo mora nela).
RAIZ = Path(__file__).resolve().parent
SRC = RAIZ / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quilha.app import main  # noqa: E402 - precisa do sys.path acima

main()
