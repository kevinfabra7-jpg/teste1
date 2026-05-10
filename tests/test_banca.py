import pytest

from src.decisao.motor_regras import Direcao
from src.gestao.banca import GestorBanca


@pytest.fixture
def banca():
    return GestorBanca(banca_inicial=1000.0, risco_por_operacao=0.02, payout=0.85)


def test_valor_proxima_operacao_2pct(banca):
    assert banca.valor_proxima_operacao() == 20.0


def test_call_win_atualiza_banca(banca):
    banca.abrir(Direcao.CALL, preco_entrada=1.0)
    op = banca.fechar_ultima(preco_saida=1.5)
    assert op is not None
    assert op.resultado == "WIN"
    assert op.pnl == pytest.approx(20.0 * 0.85)
    assert banca.banca == pytest.approx(1000 + 20 * 0.85)


def test_put_win_quando_preco_cai(banca):
    banca.abrir(Direcao.PUT, preco_entrada=1.0)
    op = banca.fechar_ultima(preco_saida=0.9)
    assert op.resultado == "WIN"


def test_loss_subtrai_valor_total(banca):
    banca.abrir(Direcao.CALL, preco_entrada=1.0)
    op = banca.fechar_ultima(preco_saida=0.5)
    assert op.resultado == "LOSS"
    assert op.pnl == -20.0
    assert banca.banca == 980.0


def test_estatisticas_consolida_resultados(banca):
    # 2 wins, 1 loss
    banca.abrir(Direcao.CALL, 1.0)
    banca.fechar_ultima(2.0)  # win
    banca.abrir(Direcao.CALL, 1.0)
    banca.fechar_ultima(2.0)  # win (mas valor recalculado pela banca atualizada)
    banca.abrir(Direcao.PUT, 1.0)
    banca.fechar_ultima(2.0)  # loss

    est = banca.estatisticas()
    assert est.total == 3
    assert est.wins == 2
    assert est.losses == 1
    assert est.taxa_acerto == pytest.approx(2 / 3)


def test_drawdown_acompanha_pico(banca):
    # win then big loss
    banca.abrir(Direcao.CALL, 1.0)
    banca.fechar_ultima(2.0)  # +17 (20 * 0.85)
    pico = banca.banca
    banca.abrir(Direcao.CALL, 1.0)
    banca.fechar_ultima(0.5)  # loss
    est = banca.estatisticas()
    assert est.drawdown_max > 0
    assert pico > 1000


def test_fechar_sem_operacao_aberta_devolve_none(banca):
    assert banca.fechar_ultima(1.0) is None
