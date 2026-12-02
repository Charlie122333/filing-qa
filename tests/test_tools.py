import pytest

from filing_qa.agent import calculate


def test_operations():
    assert calculate("add", 2, 3) == 5
    assert calculate("subtract", 2, 3) == -1
    assert calculate("multiply", 2, 3) == 6
    assert calculate("divide", 3, 2) == 1.5


def test_divide_by_zero():
    with pytest.raises(ValueError):
        calculate("divide", 1, 0)


def test_unknown_operation():
    with pytest.raises(ValueError):
        calculate("power", 2, 3)