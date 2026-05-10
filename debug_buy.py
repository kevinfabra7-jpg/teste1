"""Teste isolado da chamada buy() do pyquotex pra diagnosticar 'open_time'.

Conecta, lista ativos abertos, e tenta comprar com várias combinações de
duração/time_mode para ver qual passa.
"""
import asyncio
import os

# Garante que .env é carregado
from dotenv import load_dotenv
load_dotenv()

# Logging completo
import logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
for noisy in ("httpx", "httpcore", "websockets.client", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

from pyquotex.stable_api import Quotex


async def main():
    email = os.getenv("QUOTEX_EMAIL")
    password = os.getenv("QUOTEX_PASSWORD")
    asset = "EURUSD"

    print(f"\n=== Conectando ({email}) ===")
    client = Quotex(email=email, password=password)
    client.set_account_mode("PRACTICE")
    ok, motivo = await client.connect()
    print(f"connect --> ok={ok} motivo={motivo!r}")
    if not ok:
        return

    print("\n=== Saldo ===")
    try:
        bal = await client.get_balance()
        print(f"balance = {bal}")
    except Exception as e:
        print(f"get_balance falhou: {e}")

    print("\n=== Ativo aberto? ===")
    try:
        ok_open, msg = await client.check_asset_open(asset)
        print(f"check_asset_open({asset}) --> ok={ok_open} msg={msg!r}")
    except Exception as e:
        print(f"check_asset_open falhou: {e}")

    print("\n=== Listando ativos abertos agora ===")
    try:
        await asyncio.sleep(2)
        instruments = client.api.instruments
        abertos = []
        for inst in instruments[:200]:
            try:
                # Format: [id, symbol, name, type, ..., 1, ...] — flag of open
                # Field 14 (index) is open timestamp; field 15 is is_open boolean
                if isinstance(inst, list) and len(inst) > 15:
                    sym = inst[1]
                    is_open = inst[14] if isinstance(inst[14], bool) else None
                    if is_open is True:
                        abertos.append(sym)
            except Exception:
                pass
        print(f"abertos: {abertos[:30]}")
        if not abertos:
            # Try alternate index
            for inst in instruments[:50]:
                if isinstance(inst, list):
                    print(f"  sample: {inst[:5]} ... len={len(inst)}")
                    break
    except Exception as e:
        print(f"listar falhou: {e}")

    # Testa várias combinações
    cenarios = [
        # (amount, duracao, time_mode)
        (5.0,   60,  "TIMER"),
        (5.0,   60,  "TIME"),
        (5.0,   120, "TIMER"),
        (5.0,   180, "TIMER"),
        (200.0, 60,  "TIMER"),
        (200.0, 120, "TIMER"),
    ]

    for amount, duracao, mode in cenarios:
        print(f"\n=== buy() amount={amount} dur={duracao}s mode={mode} ===")
        try:
            ok, data = await client.buy(amount, asset, "call", duracao, time_mode=mode)
            print(f"  --> ok={ok}")
            print(f"  --> data (type={type(data).__name__}) = {data!r}")
        except Exception as e:
            print(f"  --> excecao: {type(e).__name__}: {e}")

        await asyncio.sleep(2)

    print("\n=== Fechando ===")
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
