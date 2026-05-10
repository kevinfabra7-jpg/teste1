"""App Gradio principal — Fase 1.

Orquestra o ciclo:
  Fonte (simulada/Quotex)  →  CandleBuffer
       ↓ (gr.Timer 2s)
  Indicadores  →  Motor de regras  →  Sinal
                                   ↘  (opcional) Gestão de banca em modo simulação
       ↓
  UI Gradio: gráfico Plotly + sinal + estatísticas

A coleta roda numa thread daemon com event loop asyncio próprio. A UI
faz polling do estado via `gr.Timer`. Esse design evita rodar o Gradio
inteiro em modo async — mais simples e robusto.
"""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import gradio as gr
import os

from ..analise.historico_logger import HistoricoLogger
from ..analise.indicadores import calcular_indicadores
from ..coleta.candle_buffer import CandleBuffer
from ..coleta.candle_source import CandleSource
from ..coleta.quotex_source import QuotexSource
from ..coleta.simulated_source import SimulatedSource
from ..config import Config, carregar_config
from ..decisao.ml_predictor import MLPredictor
from ..decisao.motor_regras import Direcao, MotorRegras, Sinal
from ..gestao.banca import GestorBanca
from ..utils.logger import logger
from .grafico import construir_grafico


# ──────────────────────────────────────────────────────────────────
# Estado da aplicação — uma instância por processo Gradio.
# ──────────────────────────────────────────────────────────────────
class AppEstado:
    def __init__(self, config: Config):
        self.config = config
        self.buffer = CandleBuffer(max_size=config.max_candles)

        # ── ML predictor (opcional) ──
        self.ml_predictor: Optional[MLPredictor] = None
        if config.ml_enabled:
            self.ml_predictor = MLPredictor(Path(config.ml_model_path))
            if self.ml_predictor.disponivel:
                meta = self.ml_predictor.meta
                logger.info(
                    f"🧠 ML carregado: {config.ml_model_path} "
                    f"(treino={meta.get('n_train', '?')} "
                    f"acc_test={meta.get('acc_test', float('nan')):.3f})"
                )
            else:
                logger.warning(
                    f"⚠ ML_ENABLED=true mas modelo não carregou de "
                    f"{config.ml_model_path}. Rode: python train_ml.py"
                )
                self.ml_predictor = None

        self.motor = MotorRegras(
            rsi_sobrecompra=config.rsi_sobrecompra,
            rsi_sobrevenda=config.rsi_sobrevenda,
            threshold=config.threshold_confianca,
            ret_rev_peso=config.ret_rev_peso,
            ml_peso=config.ml_peso,
            ml_predictor=self.ml_predictor,
            ml_prob_min=config.ml_prob_min,
            ml_gate=config.ml_gate,
        )
        self.banca = GestorBanca(
            banca_inicial=config.banca_inicial,
            risco_por_operacao=config.risco_por_operacao,
            payout=config.payout,
        )
        self.historico_logger = HistoricoLogger()
        self.fonte: Optional[CandleSource] = None
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.rodando = False
        self.ultimo_sinal: Optional[Sinal] = None

        # Worker server-side: roda snapshot() periodicamente independente do
        # gr.Timer (que só dispara quando há cliente WebSocket). Garante que
        # motor avalia, historico_logger grava e auto-exec dispara mesmo sem
        # browser aberto.
        self._snapshot_thread: Optional[threading.Thread] = None
        self._snapshot_lock = threading.Lock()
        self.snapshot_intervalo_seg: float = 2.0

        # Estado de operação simulada: rastreia o sinal que abriu uma op
        # ainda em curso, para fechar com o close do candle seguinte.
        self._op_aberta_em_ts: Optional[datetime] = None

        # Auto-execução de ordens reais (somente DEMO).
        self.auto_executar: bool = False
        self._ordem_em_curso: bool = False
        self._ultimo_sinal_executado_ts: Optional[datetime] = None

        # Salvaguardas de auto-exec
        self.cooldown_seg: int = 30           # tempo mínimo entre ordens
        self.max_perdas_consec: int = 3       # desliga após N losses seguidos
        self.stop_drawdown_pct: float = 0.05  # 5% de drawdown desliga
        self.max_ordens_sessao: int = 50      # hard cap por sessão
        self._ultima_ordem_ts: Optional[datetime] = None
        self._perdas_consec: int = 0
        self._ordens_sessao: int = 0
        self._motivo_desligamento: Optional[str] = None

        # Configuração mutável em tempo de execução (sobrescreve self.config).
        self.ativo_atual: str = config.ativo_padrao
        self.timeframe_atual: int = config.timeframe_segundos

        # Visibilidade dos painéis do gráfico (constantes por enquanto;
        # exposto como atributos para tornar trivial adicionar toggles de
        # UI no futuro sem mexer em `construir_grafico`).
        self.show_rsi: bool = True
        self.show_macd: bool = True
        self.show_emas: bool = True
        self.show_ret_rev: bool = True
        self.show_bb: bool = False
        self.show_stoch: bool = False
        self.show_atr: bool = False

    # ── Coleta ───────────────────────────────────────────────────
    def _criar_fonte(self) -> CandleSource:
        if self.config.data_source == "quotex":
            return QuotexSource(
                email=self.config.quotex_email,
                password=self.config.quotex_password,
                account_type=self.config.quotex_account_type,
            )
        return SimulatedSource()

    async def _consumir_stream(self) -> None:
        """Loop principal com auto-reconexão: enquanto o usuário não
        clicar Parar, religa em caso de erro ou fechamento do servidor."""
        tentativas = 0
        while self.rodando:
            try:
                self.fonte = self._criar_fonte()
                async for candle in self.fonte.stream(
                    self.ativo_atual,
                    self.timeframe_atual,
                ):
                    if not self.rodando:
                        break
                    self.buffer.adicionar(candle)
                    tentativas = 0  # reset ao receber candles
            except Exception as e:
                logger.error(f"Erro no stream de coleta: {e}")
            finally:
                if self.fonte:
                    try:
                        await self.fonte.close()
                    except Exception:
                        pass
                    self.fonte = None

            if not self.rodando:
                break

            tentativas += 1
            # Backoff exponencial mais conservador: 5, 15, 45, 120, 300 (cap 5min)
            base = 5
            espera = min(300, base * (3 ** (tentativas - 1)))
            logger.info(
                f"⏳ Stream caiu — reconectando em {espera}s (tentativa {tentativas})"
            )
            for _ in range(espera):
                if not self.rodando:
                    break
                await asyncio.sleep(1)

        self.rodando = False
        logger.info("Coleta finalizada")

    def iniciar(self) -> str:
        # Guard duplo: rodando + thread.is_alive()
        if self.rodando or (self.thread is not None and self.thread.is_alive()):
            return "Coleta já está em execução."
        self.rodando = True

        def _runner():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self._consumir_stream())
            finally:
                self.loop.close()
                self.loop = None

        self.thread = threading.Thread(target=_runner, daemon=True)
        self.thread.start()

        # Worker de snapshot server-side (independente do gr.Timer da UI)
        if (
            self._snapshot_thread is None
            or not self._snapshot_thread.is_alive()
        ):
            self._snapshot_thread = threading.Thread(
                target=self._snapshot_worker, daemon=True
            )
            self._snapshot_thread.start()

        logger.info(
            f"Coleta iniciada · fonte={self.config.data_source} · "
            f"ativo={self.config.ativo_padrao}"
        )
        return (
            f"▶ Coleta iniciada · fonte={self.config.data_source} · "
            f"ativo={self.config.ativo_padrao}"
        )

    def _snapshot_worker(self) -> None:
        """Loop server-side que dispara snapshot() periodicamente. Garante
        que o motor avalie e o histórico seja gravado mesmo sem cliente
        conectado na UI."""
        import time
        logger.info(
            f"🔄 Snapshot worker ativo (intervalo {self.snapshot_intervalo_seg:.1f}s)"
        )
        while self.rodando:
            try:
                self.snapshot()
            except Exception as e:
                logger.error(f"Snapshot worker erro: {e}")
            time.sleep(self.snapshot_intervalo_seg)
        logger.info("Snapshot worker finalizado")

    def parar(self) -> str:
        if not self.rodando:
            return "Coleta não está em execução."
        self.rodando = False
        return "■ Coleta parada"

    # ── Troca de ativo / timeframe em tempo real ─────────────────
    def _reiniciar_stream(self, motivo: str) -> str:
        """Para coleta atual (se rodando), limpa buffer e reinicia."""
        estava_rodando = self.rodando
        if estava_rodando:
            self.rodando = False
            t = self.thread
            if t is not None and t.is_alive():
                t.join(timeout=5)
        self.buffer.limpar()
        self._op_aberta_em_ts = None
        self._ordem_em_curso = False
        if estava_rodando:
            return self.iniciar() + f" ({motivo})"
        return f"Configuração atualizada: {motivo}"

    def set_timeframe(self, novo_label: str) -> str:
        """Recebe labels '5s', '30s', '1m', '5m' e converte para segundos."""
        mapa = {
            "5s": 5, "10s": 10, "15s": 15, "30s": 30,
            "1m": 60, "2m": 120, "3m": 180, "5m": 300,
        }
        seg = mapa.get(novo_label, 60)
        if seg == self.timeframe_atual:
            return f"Timeframe já é {novo_label}"
        self.timeframe_atual = seg
        return self._reiniciar_stream(f"timeframe → {novo_label}")

    # ── Auto-execução de ordens reais ────────────────────────────
    def set_auto_executar(self, valor: bool) -> str:
        """Liga/desliga envio real de ordens. Bloqueia em conta REAL."""
        if (
            valor
            and self.config.data_source == "quotex"
            and self.config.quotex_account_type.upper() != "PRACTICE"
        ):
            self.auto_executar = False
            return "⚠ Auto-execução BLOQUEADA: conta não é PRACTICE/DEMO."
        self.auto_executar = bool(valor)
        return (
            "🤖 Auto-execução LIGADA"
            if self.auto_executar
            else "⏸ Auto-execução DESLIGADA"
        )

    async def _executar_ordem_real(
        self, direcao: Direcao, valor: float
    ) -> None:
        """Envia ordem real e atualiza GestorBanca com resultado verdadeiro."""
        if self.fonte is None:
            self._ordem_em_curso = False
            return
        try:
            # Quotex OTC binary precisa de janela mínima entre entrada e
            # expiração (~60s). Usamos 120s (M2) para garantir folga e
            # evitar erro "open_time" quando estamos perto do M1 close.
            duracao_ordem = max(120, ((self.timeframe_atual + 59) // 60) * 60)
            ok, data = await self.fonte.comprar(
                self.ativo_atual,
                direcao.value,
                valor,
                duracao_ordem,
            )
            if not ok:
                logger.error(f"Falha ao enviar ordem: {data}")
                self._ordem_em_curso = False
                return
            order_id = (
                data.get("id") if isinstance(data, dict) else None
            )
            logger.info(
                f"📤 Ordem enviada: {direcao.value} R$ {valor:.2f} "
                f"({duracao_ordem}s) — id={order_id}"
            )

            # Registra no GestorBanca para que a UI mostre a operação
            preco_ref = float(self.buffer.como_dataframe()["close"].iloc[-1]) \
                if len(self.buffer) else 0.0
            self.banca.abrir(direcao, preco_ref)
            self._ordens_sessao += 1
            self._ultima_ordem_ts = datetime.now()

            # Aguarda resultado
            status, lucro = await self.fonte.aguardar_resultado(
                order_id, duracao_ordem
            )
            logger.info(
                f"📥 Resultado: {status.upper()} (lucro R$ {lucro:+.2f})"
            )

            # Atualiza contador de perdas consecutivas
            if status == "win":
                self._perdas_consec = 0
            else:
                self._perdas_consec += 1

            # Fecha no GestorBanca usando preço fictício compatível com
            # win/loss (CALL win precisa close > preco_ref → soma 1; loss subtrai 1)
            from ..decisao.motor_regras import Direcao as _D
            if status == "win":
                preco_fim = preco_ref + 1.0 if direcao == _D.CALL else preco_ref - 1.0
            else:
                preco_fim = preco_ref - 1.0 if direcao == _D.CALL else preco_ref + 1.0
            self.banca.fechar_ultima(preco_fim)

            # Avalia salvaguardas pós-ordem
            self._avaliar_salvaguardas_pos_ordem()
        finally:
            self._ordem_em_curso = False

    def _avaliar_salvaguardas_pos_ordem(self) -> None:
        """Desliga auto-exec se algum limite foi atingido."""
        if self._perdas_consec >= self.max_perdas_consec:
            self.auto_executar = False
            self._motivo_desligamento = (
                f"⚠ {self._perdas_consec} perdas consecutivas (limite "
                f"{self.max_perdas_consec})"
            )
            logger.warning(f"AUTO-EXEC DESLIGADO: {self._motivo_desligamento}")
            return

        est = self.banca.estatisticas()
        if est.drawdown_max >= self.stop_drawdown_pct:
            self.auto_executar = False
            self._motivo_desligamento = (
                f"⚠ Drawdown {est.drawdown_max:.1%} ≥ "
                f"{self.stop_drawdown_pct:.1%}"
            )
            logger.warning(f"AUTO-EXEC DESLIGADO: {self._motivo_desligamento}")
            return

        if self._ordens_sessao >= self.max_ordens_sessao:
            self.auto_executar = False
            self._motivo_desligamento = (
                f"⚠ {self._ordens_sessao} ordens nesta sessão "
                f"(limite {self.max_ordens_sessao})"
            )
            logger.warning(f"AUTO-EXEC DESLIGADO: {self._motivo_desligamento}")

    # ── Snapshot consumido pela UI ───────────────────────────────
    def snapshot(self):
        with self._snapshot_lock:
            return self._snapshot_unsafe()

    def _snapshot_unsafe(self):
        df = self.buffer.como_dataframe()
        df_ind = calcular_indicadores(
            df,
            rsi_periodo=self.config.rsi_periodo,
            ret_rev_length=self.config.ret_rev_length,
            ret_rev_ext_top=self.config.ret_rev_ext_top,
            ret_rev_ext_bot=self.config.ret_rev_ext_bot,
        )

        # Decisão do motor (HOLD se dados ainda insuficientes).
        sinal = self.motor.decidir(df_ind)

        # Loga candle fechado p/ tuner posterior (one-shot por timestamp)
        try:
            self.historico_logger.registrar(df_ind, sinal)
        except Exception as e:
            logger.error(f"Falha ao gravar histórico: {e}")

        # Log de diagnóstico: quando a confiança ultrapassa 50%, registrar
        # mesmo se for HOLD — ajuda a entender se o motor está perto do
        # threshold sem dispar.
        if (
            self.ultimo_sinal is None
            or sinal.direcao != self.ultimo_sinal.direcao
            or abs(sinal.confianca - self.ultimo_sinal.confianca) > 0.05
        ):
            if sinal.confianca >= 0.5 or sinal.direcao.value != "HOLD":
                logger.info(
                    f"🎯 Sinal: {sinal.direcao.value} "
                    f"conf={sinal.confianca:.0%} "
                    f"(threshold {self.config.threshold_confianca:.0%})"
                )
        self.ultimo_sinal = sinal

        # Operação simulada: abrir/fechar com base no fluxo de candles.
        self._atualizar_operacao_simulada(df_ind, sinal)

        tf = self.timeframe_atual
        if tf >= 60 and tf % 60 == 0:
            tf_label = f"M{tf // 60}"
        else:
            tf_label = f"S{tf}"
        fig = construir_grafico(
            df_ind,
            titulo=f"{self.ativo_atual} · {tf_label}",
            show_rsi=self.show_rsi,
            show_macd=self.show_macd,
            show_emas=self.show_emas,
            show_ret_rev=self.show_ret_rev,
            show_bb=self.show_bb,
            show_stoch=self.show_stoch,
            show_atr=self.show_atr,
        )

        # ── Texto do sinal ──
        emoji = {"CALL": "🟢", "PUT": "🔴", "HOLD": "⚪"}[sinal.direcao.value]
        linhas = [
            f"### {emoji} **{sinal.direcao.value}**",
            f"Confiança: **{sinal.confianca:.0%}** "
            f"(threshold {self.config.threshold_confianca:.0%})",
            "",
        ]
        if sinal.motivos:
            linhas.append("**Motivos:**")
            linhas.extend(f"- {m}" for m in sinal.motivos)
        txt_sinal = "\n".join(linhas)

        # ── Estatísticas ──
        est = self.banca.estatisticas()
        cor_pnl = "🟢" if est.pnl_total >= 0 else "🔴"
        info_banca = (
            f"**Banca:** R$ {est.banca_atual:,.2f}  \n"
            f"**PnL:** {cor_pnl} R$ {est.pnl_total:+,.2f}  \n"
            f"**Win / Loss / Total:** "
            f"{est.wins} / {est.losses} / {est.total}  \n"
            f"**Taxa de acerto:** {est.taxa_acerto:.1%}  \n"
            f"**Drawdown máx.:** {est.drawdown_max:.1%}  \n"
            f"**Próxima entrada:** R$ {self.banca.valor_proxima_operacao():,.2f}"
        )

        # ── Status ──
        status = "🟢 Coletando" if self.rodando else "⚪ Parado"
        info_status = (
            f"**Status:** {status}  \n"
            f"**Candles em buffer:** {len(self.buffer)} / {self.config.max_candles}  \n"
            f"**Auto-exec:** {'🟢 ON' if self.auto_executar else '⚪ OFF'}  \n"
            f"**Ordens sessão:** {self._ordens_sessao} / {self.max_ordens_sessao}  \n"
            f"**Perdas seguidas:** {self._perdas_consec} / {self.max_perdas_consec}"
        )

        # ── ML status ──
        if self.config.ml_enabled:
            if self.ml_predictor and self.ml_predictor.disponivel:
                pred = self.ml_predictor.prever_call(df_ind) if not df_ind.empty else None
                if pred is not None:
                    p_call, p_put = pred
                    direcao_ml = "CALL" if p_call > p_put else "PUT"
                    emoji_ml = "🟢" if direcao_ml == "CALL" else "🔴"
                    info_status += (
                        f"  \n**ML:** {emoji_ml} {direcao_ml} "
                        f"(P={max(p_call, p_put):.0%})"
                    )
                else:
                    info_status += "  \n**ML:** ⏳ aguardando features"
            else:
                info_status += "  \n**ML:** ⚠ habilitado mas sem modelo"

        if self._motivo_desligamento:
            info_status += f"  \n{self._motivo_desligamento}"

        return fig, txt_sinal, info_banca, info_status

    # ── Operação simulada (Fase 1: sem execução real na corretora) ──
    def _atualizar_operacao_simulada(self, df, sinal: Sinal) -> None:
        """Em modo manual, simula. Em modo auto_executar, envia ordem real
        para a corretora (apenas conta DEMO)."""
        if df.empty:
            return

        ult_ts = df.index[-1]
        ult_close = float(df["close"].iloc[-1])

        # ── Modo auto-execução: dispara ordem real ──
        if self.auto_executar:
            agora = datetime.now()
            cooldown_ok = (
                self._ultima_ordem_ts is None
                or (agora - self._ultima_ordem_ts).total_seconds() >= self.cooldown_seg
            )
            if (
                sinal.direcao in (Direcao.CALL, Direcao.PUT)
                and not self._ordem_em_curso
                and cooldown_ok
                and ult_ts != self._ultimo_sinal_executado_ts
                and self.loop is not None
                and self.loop.is_running()
            ):
                self._ordem_em_curso = True
                self._ultimo_sinal_executado_ts = ult_ts
                override = self.banca.consumir_stake_override()
                valor = override if override is not None else self.banca.valor_proxima_operacao()
                if override is not None:
                    logger.info(f"💰 Stake override (auto-exec): R$ {valor:.2f}")
                asyncio.run_coroutine_threadsafe(
                    self._executar_ordem_real(sinal.direcao, valor),
                    self.loop,
                )
            return  # não roda simulação em paralelo com execução real

        # ── Modo simulado (default) ──
        if (
            self._op_aberta_em_ts is not None
            and ult_ts > self._op_aberta_em_ts
        ):
            op_fechada = self.banca.fechar_ultima(ult_close)
            if op_fechada:
                logger.info(
                    f"Operação encerrada: {op_fechada.direcao.value} "
                    f"{op_fechada.resultado} (PnL R$ {op_fechada.pnl:+.2f})"
                )
            self._op_aberta_em_ts = None

        if (
            sinal.direcao in (Direcao.CALL, Direcao.PUT)
            and self._op_aberta_em_ts is None
        ):
            self.banca.abrir(sinal.direcao, ult_close)
            self._op_aberta_em_ts = ult_ts
            logger.info(
                f"Operação aberta: {sinal.direcao.value} @ {ult_close:.5f} "
                f"(confiança {sinal.confianca:.0%})"
            )


# ──────────────────────────────────────────────────────────────────
# Construção da interface Gradio (gr.Blocks)
# ──────────────────────────────────────────────────────────────────
CSS_CUSTOMIZADO = """
#app-root { max-width: 1400px; margin: 0 auto; }
.titulo-app {
    font-size: 1.4rem; font-weight: 800; letter-spacing: 1px;
    color: #f1f5f9; padding: 8px 4px; text-transform: uppercase;
}
.titulo-app .destaque { color: #2563eb; }
.subtitulo { color: #94a3b8; font-size: 0.85rem; }
"""


TIMEFRAMES = ["5s", "10s", "15s", "30s", "1m", "2m", "3m", "5m"]


def _label_tf(seg: int) -> str:
    if seg < 60:
        return f"{seg}s"
    return f"{seg // 60}m"


def construir_interface(estado: AppEstado) -> gr.Blocks:
    with gr.Blocks(title="Drakx v1") as app:
        gr.HTML(
            '<div class="titulo-app">'
            'Drakx<span class="destaque"> v1</span> · '
            'Análise e Auto execução binária'
            '</div>'
            '<div class="subtitulo">'
            f'Fonte: {estado.config.data_source} · '
            f'Ativo: {estado.config.ativo_padrao} · '
            f'Threshold: {estado.config.threshold_confianca:.0%}'
            '</div>'
        )

        with gr.Row():
            with gr.Column(scale=3):
                grafico = gr.Plot(label=None, show_label=False)

            with gr.Column(scale=1):
                with gr.Row():
                    btn_iniciar = gr.Button("▶ Iniciar", variant="primary")
                    btn_parar = gr.Button("■ Parar", variant="stop")

                tf_dd = gr.Dropdown(
                    choices=TIMEFRAMES,
                    value=_label_tf(estado.timeframe_atual),
                    label="⏱️ Timeframe",
                    interactive=True,
                )

                auto_chk = gr.Checkbox(
                    label="🤖 Auto-executar ordens (DEMO)",
                    value=False,
                )

                log_md = gr.Markdown("")
                status_md = gr.Markdown("**Status:** ⚪ Parado")

                gr.Markdown("---")
                gr.Markdown("### 🎯 Sinal atual")
                sinal_md = gr.Markdown("Aguardando dados...")

                gr.Markdown("---")
                gr.Markdown("### 💰 Banca")
                banca_md = gr.Markdown("")

        # Atualização periódica via gr.Timer (Gradio 4.x+)
        timer = gr.Timer(value=2.0, active=True)

        # Eventos
        btn_iniciar.click(fn=estado.iniciar, outputs=log_md)
        btn_parar.click(fn=estado.parar, outputs=log_md)
        auto_chk.change(fn=estado.set_auto_executar, inputs=auto_chk, outputs=log_md)
        tf_dd.change(fn=estado.set_timeframe, inputs=tf_dd, outputs=log_md)
        timer.tick(
            fn=estado.snapshot,
            outputs=[grafico, sinal_md, banca_md, status_md],
        )
        app.load(
            fn=estado.snapshot,
            outputs=[grafico, sinal_md, banca_md, status_md],
        )

    return app


def main() -> None:
    config = carregar_config()
    estado = AppEstado(config)
    app = construir_interface(estado)
    tema = gr.themes.Base(primary_hue="blue", neutral_hue="slate")
    logger.info("Iniciando servidor Gradio em http://127.0.0.1:7861")
    # Auto-start da coleta (auto_executar permanece OFF por segurança).
    # Evita que reinicializações do processo deixem o app parado.
    if config.data_source == "quotex":
        estado.iniciar()
    # Use port from environment if set, fallback to 7861
    port = int(os.getenv("GRADIO_SERVER_PORT", "7861"))
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        inbrowser=True,
        theme=tema,
        css=CSS_CUSTOMIZADO,
    )


if __name__ == "__main__":
    main()
