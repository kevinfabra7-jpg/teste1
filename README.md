# Drakx v1 — Análise e Auto Execução Binária

App Gradio para análise técnica de candles em tempo real (Quotex DEMO ou
fonte simulada) com motor de regras CALL/PUT e auto-execução opcional.

> ⚠️ **Educacional.** Use **apenas conta DEMO/PRACTICE**. Automação pode
> violar os Termos de Uso da corretora.

## Funcionalidades

- 📊 Coleta em tempo real (Quotex via [pyquotex](https://github.com/cleitonleonel/pyquotex), fonte simulada para dev)
- 📈 Indicadores: RSI, MACD, EMAs, **RET E REV** (port do script QSL), Bollinger, Stochastic, ATR
- 🧠 Motor de regras com votação ponderada e threshold de confiança
- 🤖 Auto-execução de ordens binárias na DEMO com salvaguardas (cooldown, max perdas, stop drawdown, max ordens)
- 🔁 Auto-reconexão com backoff exponencial
- 💰 Gestor de banca com PnL, taxa de acerto, drawdown
- 🎚️ Seleção de timeframe na UI
- ✅ 37 testes pytest

## Pré-requisitos

- **Python 3.12+**
- **Conta Quotex DEMO** ativa (login em https://qxbroker.com)
- Chrome (ou Edge) para extrair sessão

## Instalação

```bash
# Clone (ou copia o diretório)
cd <pasta-do-projeto>

# Cria venv
python -m venv .venv

# Ativa (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# ou (bash/Linux/Mac)
source .venv/bin/activate

# Instala dependências
pip install -r requirements.txt
```

## Configuração

### 1. Criar `.env`

Copie [`.env.example`](.env.example) para `.env` e ajuste:

```ini
DATA_SOURCE=quotex          # ou "simulated" para rodar offline
QUOTEX_EMAIL=seu@email.com
QUOTEX_PASSWORD=sua_senha   # (não é usada se a sessão estiver importada)
QUOTEX_ACCOUNT_TYPE=PRACTICE

ATIVO_PADRAO=EURUSD_otc
TIMEFRAME_SEGUNDOS=60       # 5, 10, 15, 30, 60, 120, 180, 300
MAX_CANDLES=200

THRESHOLD_CONFIANCA=0.50    # 0.0 a 1.0 (50% = 2 de 4 regras alinhadas)
RSI_PERIODO=14
RSI_SOBRECOMPRA=70
RSI_SOBREVENDA=30

BANCA_INICIAL=1000.0
RISCO_POR_OPERACAO=0.02
PAYOUT=0.85

RET_REV_LENGTH=5
RET_REV_EXT_TOP=8
RET_REV_EXT_BOT=-8
RET_REV_PESO=1.2
```

### 2. Importar sessão do navegador (obrigatório para Quotex)

A Quotex bloqueia login programático com User-Agent não-browser, então
o `pyquotex` precisa de uma sessão viva extraída do Chrome.

**Passos:**

1. Logue em https://qxbroker.com no Chrome (deixe na página `/trade`)
2. Abra DevTools (`F12`)
3. Aba **Network** → recarregue (`F5`) → clique em qualquer request
   `qxbroker.com` → painel **Request Headers** → copie a linha `Cookie:`
   completa
4. Aba **Console** → digite e copie o resultado:
   ```js
   window.settings.token
   ```
5. Crie [`session.json`](session.json) na raiz do projeto:

```json
{
    "seu@email.com": {
        "cookies": "<cole aqui o header Cookie completo>",
        "token": "<cole aqui o window.settings.token>",
        "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36"
    }
}
```

> 💡 Use o seu **próprio User-Agent** (Console → `navigator.userAgent`).

> ⚠️ Tokens rotacionam após algumas horas ou ao logar de outro lugar.
> Se aparecer `Websocket connection rejected` repetidamente, refresque
> a aba e atualize `session.json`.

## Rodando

```bash
python main.py
```

Abre http://127.0.0.1:7861 automaticamente. A coleta inicia sozinha
(auto-start). O checkbox **🤖 Auto-executar (DEMO)** começa **desligado**
por segurança.

### Controles na UI

- **▶ Iniciar / ■ Parar** — controla o loop de coleta
- **⏱️ Timeframe** — troca o período (reinicia o stream)
- **🤖 Auto-executar** — ativa envio real de ordens à Quotex DEMO
- **🎯 Sinal atual** — última decisão do motor + motivos
- **💰 Banca** — PnL acumulado, win-rate, drawdown
- **Status** — contador de ordens, perdas seguidas, motivo de desligamento

### Salvaguardas (auto-exec)

Configuráveis em [`src/interface/app.py`](src/interface/app.py) (`AppEstado.__init__`):

| Salvaguarda | Default | Comportamento |
|---|---|---|
| `cooldown_seg` | 30 s | Tempo mínimo entre ordens |
| `max_perdas_consec` | 3 | Desliga auto-exec após N losses seguidas |
| `stop_drawdown_pct` | 5 % | Desliga auto-exec se drawdown ≥ X% |
| `max_ordens_sessao` | 50 | Hard cap por sessão |

## Testes

```bash
python -m pytest tests/ -v
```

37 testes cobrindo motor de regras, banca, indicadores, RET E REV e
buffer de candles.

## Modo Simulado (sem Quotex)

Para desenvolvimento/teste do pipeline sem credenciais:

```ini
# .env
DATA_SOURCE=simulated
```

Gera candles via random walk lognormal, pré-popula 80 candles de
histórico e emite 1 candle/timeframe. Útil para validar UI/motor.

## Estrutura

```
src/
├── analise/          # Indicadores (RSI/MACD/EMA/RET-REV/BB/Stoch/ATR)
├── coleta/           # Fontes (Quotex, simulada) + buffer
├── decisao/          # Motor de regras de votação
├── gestao/           # Gestor de banca
├── interface/        # App Gradio + gráfico Plotly
├── utils/            # Logger
└── config.py         # Carrega .env

tests/                # 37 testes pytest
session.json          # Cookies/token Quotex (gitignored)
.env                  # Configuração runtime (gitignored)
main.py               # Entry point
```

## Troubleshooting

| Sintoma | Causa provável | Solução |
|---|---|---|
| `Login failed. E-mail ou senha inválidos` | Anti-bot Quotex (UA `Quotex/1.0`) | Importar sessão do navegador (passo acima) |
| `Websocket connection rejected` | Token expirado ou stale | Refrescar `session.json` |
| `Websocket error: HTTP 429` | Rate limit Cloudflare | Parar app, esperar 5–15 min |
| `timed out during opening handshake` | Conexão derrubada (single-session ou rede) | Auto-reconnect cuida; se persistir, refrescar sessão |
| Conexão cai após ~30–50s | Quotex enforça uma sessão por SSID | Fechar a aba do navegador antes de rodar o app |

## Licença

Uso pessoal/educacional.
