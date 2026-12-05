from datetime import date

import pytest

from ledgerlens.models import fiscal_year_of


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        (date(2023, 1, 1), 2022),
        (date(2021, 1, 3), 2020),
        (date(2024, 1, 31), 2024),
        (date(2024, 9, 28), 2024),
        (date(2023, 12, 31), 2023),
        (date(2023, 1, 7), 2022),
        (date(2023, 1, 8), 2023),
    ],
)
def test_fiscal_year_of(end: date, expected: int) -> None:
    assert fiscal_year_of(end) == expected
