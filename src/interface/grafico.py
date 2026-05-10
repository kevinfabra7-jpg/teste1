"""Construção do gráfico Plotly: candles + EMAs + RSI + MACD em subplots.

A paleta segue as cores do protótipo (variables.css) — fundo escuro
#0a0e1a, verde #10b981, vermelho #ef4444, azul #2563eb.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Paleta (sincronizada com prototipo/css/variables.css)
COR_FUNDO = "#0a0e1a"
COR_GRID = "#1e293b"
COR_VERDE = "#10b981"
COR_VERMELHO = "#ef4444"
COR_AZUL = "#60a5fa"
COR_ROSA = "#ec4899"
COR_CIANO = "#06b6d4"


def construir_grafico(
    df: pd.DataFrame,
    titulo: str = "Candles",
    show_rsi: bool = True,
    show_macd: bool = True,
    show_emas: bool = True,
    show_ret_rev: bool = True,
    show_bb: bool = False,
    show_stoch: bool = False,
    show_atr: bool = False,
) -> go.Figure:
    """Renderiza o gráfico completo. Tolera DataFrame vazio."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            title="Aguardando dados...",
            paper_bgcolor=COR_FUNDO,
            plot_bgcolor=COR_FUNDO,
            height=600,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        return fig

    tem_ret_rev = (
        show_ret_rev
        and "rr_high" in df.columns
        and "rr_low" in df.columns
    )

    # Monta lista de painéis dinamicamente
    paineis = ["Candles"]
    if show_rsi:
        paineis.append("RSI")
    if show_macd:
        paineis.append("MACD")
    if show_stoch and "stoch_k" in df.columns:
        paineis.append("Stochastic")
    if show_atr and "atr" in df.columns:
        paineis.append("ATR")
    if tem_ret_rev:
        paineis.append("RET E REV")
    n_paineis = len(paineis)

    # Painel principal sempre 50%, restante divide igualmente
    if n_paineis == 1:
        row_heights = [1.0]
    else:
        principal = 0.5
        sec = (1.0 - principal) / (n_paineis - 1)
        row_heights = [principal] + [sec] * (n_paineis - 1)

    fig = make_subplots(
        rows=n_paineis,
        cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.035,
        subplot_titles=paineis,
    )

    # Mapeia nome do painel para índice de linha (1-based)
    linha = {nome: i + 1 for i, nome in enumerate(paineis)}

    # ── Linha 1: candles + EMAs ──
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            increasing_line_color=COR_VERDE,
            decreasing_line_color=COR_VERMELHO,
            increasing_fillcolor=COR_VERDE,
            decreasing_fillcolor=COR_VERMELHO,
            name="Preço",
            showlegend=False,
        ),
        row=1, col=1,
    )

    if show_emas:
        for col, cor, nome in [
            ("ema_9", COR_AZUL, "EMA 9"),
            ("ema_21", COR_ROSA, "EMA 21"),
        ]:
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index, y=df[col], mode="lines",
                        name=nome, line=dict(width=1.5, color=cor),
                    ),
                    row=1, col=1,
                )

    # ── Bollinger Bands no painel principal ──
    if show_bb and {"bb_up", "bb_mid", "bb_dn"}.issubset(df.columns):
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["bb_up"], mode="lines",
                name="BB sup", line=dict(width=1, color="#a78bfa"),
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["bb_dn"], mode="lines",
                name="BB inf", line=dict(width=1, color="#a78bfa"),
                fill="tonexty", fillcolor="rgba(167,139,250,0.08)",
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["bb_mid"], mode="lines",
                name="BB méd", line=dict(width=1, color="#a78bfa", dash="dot"),
                showlegend=False,
            ),
            row=1, col=1,
        )

    # ── RSI ──
    if show_rsi and "rsi" in df.columns and "RSI" in linha:
        r = linha["RSI"]
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["rsi"], mode="lines",
                name="RSI", line=dict(color=COR_CIANO, width=1.5),
                showlegend=False,
            ),
            row=r, col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color=COR_VERMELHO,
                      opacity=0.5, row=r, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=COR_VERDE,
                      opacity=0.5, row=r, col=1)

    # ── MACD ──
    if (
        show_macd
        and "macd" in df.columns
        and "macd_signal" in df.columns
        and "MACD" in linha
    ):
        r = linha["MACD"]
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["macd"], mode="lines",
                name="MACD", line=dict(color=COR_AZUL, width=1.5),
                showlegend=False,
            ),
            row=r, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["macd_signal"], mode="lines",
                name="Signal", line=dict(color=COR_ROSA, width=1.5),
                showlegend=False,
            ),
            row=r, col=1,
        )
        if "macd_hist" in df.columns:
            cores_hist = [
                COR_VERDE if v >= 0 else COR_VERMELHO
                for v in df["macd_hist"].fillna(0)
            ]
            fig.add_trace(
                go.Bar(
                    x=df.index, y=df["macd_hist"], name="Hist",
                    marker_color=cores_hist, opacity=0.5,
                    showlegend=False,
                ),
                row=r, col=1,
            )

    # ── Stochastic ──
    if (
        show_stoch
        and "stoch_k" in df.columns
        and "stoch_d" in df.columns
        and "Stochastic" in linha
    ):
        r = linha["Stochastic"]
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["stoch_k"], mode="lines",
                name="%K", line=dict(color=COR_CIANO, width=1.5),
                showlegend=False,
            ),
            row=r, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["stoch_d"], mode="lines",
                name="%D", line=dict(color=COR_ROSA, width=1.2),
                showlegend=False,
            ),
            row=r, col=1,
        )
        fig.add_hline(y=80, line_dash="dash", line_color=COR_VERMELHO,
                      opacity=0.5, row=r, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color=COR_VERDE,
                      opacity=0.5, row=r, col=1)

    # ── ATR ──
    if show_atr and "atr" in df.columns and "ATR" in linha:
        r = linha["ATR"]
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["atr"], mode="lines",
                name="ATR", line=dict(color="#fb923c", width=1.5),
                showlegend=False,
            ),
            row=r, col=1,
        )

    # ── RET E REV ──
    if tem_ret_rev and "RET E REV" in linha:
        r = linha["RET E REV"]
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["rr_open"],
                high=df["rr_high"],
                low=df["rr_low"],
                close=df["rr_close"],
                increasing_line_color=COR_VERDE,
                decreasing_line_color=COR_VERMELHO,
                increasing_fillcolor=COR_VERDE,
                decreasing_fillcolor=COR_VERMELHO,
                name="RET-REV",
                showlegend=False,
            ),
            row=r, col=1,
        )
        ext_top = float(df["rr_ext_top"].iloc[-1]) if "rr_ext_top" in df.columns else 8.0
        ext_bot = float(df["rr_ext_bot"].iloc[-1]) if "rr_ext_bot" in df.columns else -8.0
        fig.add_hline(
            y=ext_top, line_dash="dash", line_color=COR_VERMELHO,
            opacity=0.6, row=r, col=1,
        )
        fig.add_hline(
            y=ext_bot, line_dash="dash", line_color=COR_VERDE,
            opacity=0.6, row=r, col=1,
        )

        # Marca disparos no painel principal de candles
        if df["rr_put"].any():
            disp = df[df["rr_put"]]
            fig.add_trace(
                go.Scatter(
                    x=disp.index, y=disp["high"] * 1.0008,
                    mode="markers", name="PUT (RR)",
                    marker=dict(symbol="triangle-down", size=10,
                                color="#fbbf24"),
                    showlegend=False,
                ),
                row=1, col=1,
            )
        if df["rr_call"].any():
            disp = df[df["rr_call"]]
            fig.add_trace(
                go.Scatter(
                    x=disp.index, y=disp["low"] * 0.9992,
                    mode="markers", name="CALL (RR)",
                    marker=dict(symbol="triangle-up", size=10,
                                color="#fbbf24"),
                    showlegend=False,
                ),
                row=1, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        title=titulo,
        paper_bgcolor=COR_FUNDO,
        plot_bgcolor=COR_FUNDO,
        height=620 + 90 * (n_paineis - 1),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_rangeslider_visible=False,
        font=dict(family="Inter, sans-serif", color="#f1f5f9"),
        # Habilita ferramentas de desenho na toolbar
        modebar_add=[
            "drawline", "drawopenpath", "drawclosedpath",
            "drawcircle", "drawrect", "eraseshape",
        ],
        newshape=dict(
            line=dict(color="#fbbf24", width=2),
            fillcolor="rgba(251,191,36,0.1)",
        ),
        dragmode="zoom",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor=COR_GRID, zeroline=False)

    return fig
