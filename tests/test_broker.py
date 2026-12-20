import pandas as pd
import pytest

from bot.broker import Order, PaperBroker, Side

T0, T1, T2 = (pd.Timestamp(d) for d in ("2024-01-02", "2024-01-03", "2024-01-04"))


def bar(open_, close):
    return {"open": open_, "close": close}


def test_order_fills_at_next_open_with_slippage_and_commission():
    b = PaperBroker(1_000, commission_per_trade=1.0, slippage_bps=100)  # 1% slippage
    b.submit_order(Order("X", Side.BUY, 5))
    assert b.get_position("X") is None          # nothing happens until the next bar
    fills = b.on_bar("X", T1, bar(100, 110))
    assert fills[0].price == pytest.approx(101.0)
    assert b.cash == pytest.approx(1_000 - 5 * 101 - 1)
    assert b.get_equity() == pytest.approx(b.cash + 5 * 110)  # marked to close


def test_round_trip_pnl_includes_all_costs():
    b = PaperBroker(1_000, commission_per_trade=1.0, slippage_bps=0)
    b.submit_order(Order("X", Side.BUY, 10))
    b.on_bar("X", T1, bar(50, 50))
    b.submit_order(Order("X", Side.SELL, 10))
    b.on_bar("X", T2, bar(60, 60))
    trade = b.closed_trades[0]
    assert trade.pnl == pytest.approx(10 * 60 - 1 - (10 * 50 + 1))   # = 98
    assert b.cash == pytest.approx(1_000 + 98)
    assert b.get_position("X") is None


def test_buy_is_reduced_if_price_gaps_above_cash():
    b = PaperBroker(1_000)
    b.submit_order(Order("X", Side.BUY, 10))       # sized for $100
    b.on_bar("X", T1, bar(200, 200))               # gapped to $200
    assert b.get_position("X").qty == 5
    assert b.cash >= 0


def test_cannot_sell_what_you_dont_own():
    b = PaperBroker(1_000)
    b.submit_order(Order("X", Side.SELL, 3))
    assert b.on_bar("X", T1, bar(10, 10)) == []
    assert b.cash == 1_000


def test_zero_qty_order_rejected():
    with pytest.raises(ValueError):
        PaperBroker(1_000).submit_order(Order("X", Side.BUY, 0))
