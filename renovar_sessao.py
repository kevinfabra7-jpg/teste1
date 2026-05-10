"""Renova a sessao Quotex (session.json).

Uso: python renovar_sessao.py

O que faz:
  1. Invalida o token antigo no session.json (forca re-login)
  2. Conecta ao Quotex usando pyquotex (login HTTP direto)
  3. Apos login bem-sucedido, o pyquotex atualiza session.json automaticamente
  4. Testa a conexao mostrando o saldo da conta DEMO
"""
import asyncio
import json
import sys
import os
from pathlib import Path

# Forca UTF-8 no stdout para evitar UnicodeEncodeError no Windows
if sys.stdout.encoding != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()

SESSION_FILE = Path("session.json")


def invalidar_token():
    """Limpa o token no session.json para forcar re-autenticacao."""
    email = os.getenv("QUOTEX_EMAIL", "").strip()
    if not SESSION_FILE.exists():
        print("[INFO] session.json nao encontrado - sera criado no login.")
        return

    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        print("[WARN] session.json corrompido - sera recriado.")
        SESSION_FILE.unlink(missing_ok=True)
        return

    if email in data:
        old_token = data[email].get("token", "(vazio)")
        data[email]["token"] = None
        data[email]["cookies"] = None
        SESSION_FILE.write_text(json.dumps(data, indent=4), encoding="utf-8")
        if old_token and len(str(old_token)) > 20:
            print(f"[OK] Token antigo invalidado (era: {str(old_token)[:20]}...)")
        else:
            print(f"[OK] Token antigo invalidado")
    else:
        print(f"[INFO] Email '{email}' nao encontrado no session.json - login fresh.")


async def renovar():
    email = os.getenv("QUOTEX_EMAIL", "").strip()
    password = os.getenv("QUOTEX_PASSWORD", "").strip()
    account_type = os.getenv("QUOTEX_ACCOUNT_TYPE", "PRACTICE").strip().upper()

    if not email or not password:
        print("[ERRO] QUOTEX_EMAIL e QUOTEX_PASSWORD devem estar definidos no .env")
        sys.exit(1)

    print(f"\n  Email: {email}")
    print(f"  Conta: {account_type}")
    print()

    # Passo 1: invalida sessao antiga
    invalidar_token()

    # Passo 2: importa pyquotex e conecta
    try:
        from pyquotex.stable_api import Quotex
    except ImportError:
        print("[ERRO] pyquotex nao esta instalado. Instale com:")
        print("   pip install pyquotex")
        sys.exit(1)

    print("\n[...] Conectando ao Quotex (login HTTP)...")
    print("     Se pedir OTP/2FA, digite o codigo no terminal.\n")

    client = Quotex(email=email, password=password)

    try:
        client.set_account_mode(account_type)
    except AttributeError:
        client.account_type = account_type

    # Tenta conectar (ate 3 tentativas)
    ok = False
    for tentativa in range(1, 4):
        print(f"   Tentativa {tentativa}/3...")
        check, reason = await client.connect()
        if check:
            ok = True
            print(f"   [OK] Conectado: {reason}")
            break
        else:
            print(f"   [WARN] Falhou: {reason}")
            if tentativa < 3:
                print("   Aguardando 3s antes de tentar novamente...")
                await asyncio.sleep(3)

    if not ok:
        print("\n[ERRO] Nao foi possivel conectar apos 3 tentativas.")
        print("   Verifique suas credenciais no .env e tente novamente.")
        await _fechar(client)
        sys.exit(1)

    # Passo 3: Verifica se session.json foi atualizado
    if SESSION_FILE.exists():
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        if email in data and data[email].get("token"):
            token = data[email]["token"]
            cookies = data[email].get("cookies", "")
            cookie_count = len(cookies.split(";")) if cookies else 0
            print(f"\n[OK] session.json atualizado com sucesso!")
            print(f"   Token: {str(token)[:30]}...")
            print(f"   Cookies: {cookie_count} itens")
        else:
            print("\n[WARN] session.json existe mas token nao foi preenchido.")
    else:
        print("\n[WARN] session.json nao foi criado.")

    # Passo 4: Testa buscando saldo
    try:
        balance = await client.get_balance()
        print(f"\n[OK] Saldo ({account_type}): R$ {balance:,.2f}")
    except Exception as e:
        print(f"\n[WARN] Nao foi possivel obter saldo: {e}")

    await _fechar(client)
    print("\n=== Sessao renovada! Agora pode rodar: python main.py ===")


async def _fechar(client):
    try:
        await client.close()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(renovar())
