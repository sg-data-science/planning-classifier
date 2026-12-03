"""The prediction filter in config.py, also used before clef-flash labelling"""

import pandas as pd
import pytest

from config import filter_in_scope


def test_filter_in_scope():
    df = pd.DataFrame(
        {
            "appl_desc_is": [
                "Planning Permission",  # kept
                "Approval of Matters Specified in Conditions",  # kept
                "Planning Permission",  # kept, blank development type
                "Non Material Variation",  # out of scope application type
                None,  # blank application type
                "Planning Permission",  # out of scope development type
            ],
            "dev_desc_is": [
                "housing",
                "amsc",
                None,
                "housing",
                "housing",
                "minerals",
            ],
        }
    )
    assert filter_in_scope(df).index.tolist() == [0, 1, 2]


def test_filter_needs_its_columns():
    with pytest.raises(ValueError, match="--no-filter"):
        filter_in_scope(pd.DataFrame({"proposal": ["Erection of dwellinghouse"]}))
