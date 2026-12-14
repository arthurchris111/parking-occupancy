import pytest

from training.splits import Group, split_by_date, split_with_holdout_lot


def groups():
    return [Group(lot, f"2012-10-{d:02d}", 10) for lot in ("A", "B") for d in range(1, 21)]


def test_each_day_goes_to_exactly_one_split_and_ratios_are_close():
    a = split_by_date(groups())
    assert len(a) == 40
    counts = {s: sum(v == s for v in a.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 28, "val": 6, "test": 6}


def test_every_lot_appears_in_every_split():
    a = split_by_date(groups())
    for lot in ("A", "B"):
        assert {s for (l, _), s in a.items() if l == lot} == {"train", "val", "test"}


def test_split_is_reproducible():
    assert split_by_date(groups(), seed=1) == split_by_date(groups(), seed=1)


def test_holdout_lot_is_only_in_test():
    a = split_with_holdout_lot(groups(), "B")
    assert {s for (l, _), s in a.items() if l == "B"} == {"test"}
    assert {s for (l, _), s in a.items() if l == "A"} == {"train", "val"}


def test_unknown_holdout_lot_raises():
    with pytest.raises(ValueError):
        split_with_holdout_lot(groups(), "Z")
