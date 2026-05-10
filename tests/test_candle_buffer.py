from datetime import datetime, timezone, timedelta

from src.coleta.candle_buffer import Candle, CandleBuffer


def _candle(ts: datetime, close: float = 1.10) -> Candle:
    return Candle(
        timestamp=ts, open=close, high=close, low=close, close=close
    )


def test_buffer_mantem_max_size():
    buf = CandleBuffer(max_size=3)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(5):
        buf.adicionar(_candle(base + timedelta(seconds=i)))
    assert len(buf) == 3
    df = buf.como_dataframe()
    # Deve ter os 3 mais recentes
    assert df.index[0] == base + timedelta(seconds=2)
    assert df.index[-1] == base + timedelta(seconds=4)


def test_buffer_atualiza_in_place_no_mesmo_timestamp():
    buf = CandleBuffer(max_size=10)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    buf.adicionar(_candle(ts, close=1.0))
    buf.adicionar(_candle(ts, close=2.0))
    assert len(buf) == 1
    df = buf.como_dataframe()
    assert df["close"].iloc[-1] == 2.0


def test_buffer_limpar():
    buf = CandleBuffer(max_size=10)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(3):
        buf.adicionar(_candle(base + timedelta(seconds=i)))
    assert len(buf) == 3
    buf.limpar()
    assert len(buf) == 0


def test_dataframe_vazio_quando_buffer_vazio():
    buf = CandleBuffer(max_size=5)
    df = buf.como_dataframe()
    assert df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
