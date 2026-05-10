"""Entry point — executa: python main.py

Pré-requisitos:
    1. python -m venv .venv && .venv\\Scripts\\activate   (Windows / PowerShell)
       ou: python -m venv .venv && source .venv/bin/activate  (Linux/Mac)
    2. pip install -r requirements.txt
    3. copie .env.example para .env e ajuste se quiser usar Quotex
       (o padrão DATA_SOURCE=simulated não exige credenciais).
"""
from src.interface.app import main

if __name__ == "__main__":
    main()
