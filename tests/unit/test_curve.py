from datetime import date as D

import numpy as np
import pytest

from bondengine.curve import CurveQuote, DiscountCurve
from bondengine.datagen import DEFAULT_CURVE


def test_bootstrap_reprices_inputs(curve):
    for q in DEFAULT_CURVE:
        if q.kind == "deposit":
            assert float(curve.df(q.tenor)) == pytest.approx(1 / (1 + q.rate * q.tenor), rel=1e-15)
        else:
            ts = np.arange(1, round(q.tenor * 2) + 1) / 2
            pv = q.rate / 2 * curve.df(ts).sum() + float(curve.df(q.tenor))
            assert pv == pytest.approx(1.0, abs=1e-12)


def test_discount_factors_positive_and_decreasing(curve):
    t = np.linspace(0, 50, 2001)
    df = curve.df(t)
    assert df[0] == 1.0 and np.all(df > 0) and np.all(np.diff(df) < 0)


def test_parallel_bump_is_exact_shift(curve):
    t = np.array([0.3, 2.7, 12.0, 45.0])
    up = curve.bumped(0.01)
    assert np.allclose(up.zero_rate(t) - curve.zero_rate(t), 0.01, atol=1e-14)


def test_flat_curve_and_extrapolation():
    c = DiscountCurve.from_zero_rates(D(2026, 1, 1), [1, 10], [0.05, 0.05])
    assert float(c.df(30)) == pytest.approx(1.05**-30, rel=1e-12)


@pytest.mark.parametrize(
    "quotes",
    [
        [],
        [CurveQuote(1, 0.05), CurveQuote(1, 0.06)],
        [CurveQuote(1.3, 0.05, "par")],
        [CurveQuote(1, 0.05, "swap")],  # type: ignore[arg-type]
    ],
)
def test_bad_quotes_rejected(quotes):
    with pytest.raises(ValueError):
        DiscountCurve.bootstrap(D(2026, 1, 1), quotes)


def test_negative_time_rejected(curve):
    with pytest.raises(ValueError):
        curve.df(-0.1)
