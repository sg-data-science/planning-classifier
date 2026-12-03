"""The stage 2 rules in n_homes.py, one row per kind of proposal text"""

import pytest

from n_homes import estimate_n_homes, n_homes_class


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a number before a home noun
        ("Erection of 22no. houses", (22, "count")),
        (
            "Erection of 4 no. detached dwellinghouses and associated works",
            (4, "count"),
        ),
        ("Formation of 14 flatted dwellings", (14, "count")),
        ("Erection of 6 x flats", (6, "count")),
        ("Erection of 150 houses", (150, "count")),
        ("Erection of two dwellinghouses", (2, "count")),
        ("Conversion of barn to form three dwellings", (3, "count")),
        ("Erection of single dwellinghouse", (1, "count")),
        # numbers that are not a count of homes
        ("Erection of 3 storey dwellinghouse", (1, "single")),
        ("Erection of 1.5 storey dwellinghouse", (1, "single")),
        ("Erection of 4 bedroom house", (1, "single")),
        (
            "Variation of condition 3 of planning permission for dwellinghouse",
            (1, "single"),
        ),
        (
            "Discharge of condition 12 (drainage) for erection of 40 dwellings",
            (40, "count"),
        ),
        # homes demolished are not homes created
        ("Demolition of 24 flats and erection of 12 dwellings", (12, "count")),
        # plot ranges
        ("Erection of dwellinghouses on plots 22-25 and 31-32", (6, "plots")),
        # no number
        ("Erection of dwellinghouse", (1, "single")),
        ("Change of use from shop to flat", (1, "single")),
        ("Residential development (in principle)", (None, "unknown")),
        ("Mixed use development comprising retail and residential", (None, "unknown")),
        ("Installation of solar panels", (None, "none")),
        ("Erection of garage", (None, "none")),
        (None, (None, "none")),
    ],
)
def test_estimate_n_homes(text, expected):
    assert estimate_n_homes(text) == expected


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (None, None),
        (0, None),
        (1, "1"),
        (10, "10"),
        (11, "more than 10"),
        (250, "more than 10"),
    ],
)
def test_n_homes_class(n, expected):
    assert n_homes_class(n) == expected
