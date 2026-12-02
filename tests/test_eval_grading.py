from decimal import Decimal
from sqlagent.eval import results_match


def test_extra_and_reordered_columns_ok():
    ok, _ = results_match(["a"], [(1,), (2,)], ["x", "a"], [("z", 2), ("y", 1)], ordered=False)
    assert ok


def test_row_order_matters_only_when_ordered():
    g, m = [(1,), (2,)], [(2,), (1,)]
    assert results_match(["a"], g, ["a"], m, ordered=False)[0]
    assert not results_match(["a"], g, ["a"], m, ordered=True)[0]


def test_numeric_tolerance_decimal_vs_float():
    assert results_match(["a"], [(Decimal("3.10"),)], ["a"], [(3.1000001,)], False)[0]


def test_wrong_value_fails():
    assert not results_match(["a"], [(1,)], ["a"], [(2,)], False)[0]


def test_joint_row_mismatch_detected():
    g = [(1, "a"), (2, "b")]
    m = [(1, "b"), (2, "a")]
    assert not results_match(["n", "s"], g, ["n", "s"], m, False)[0]
