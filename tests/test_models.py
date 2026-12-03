"""The models committed in models/ load with this scikit-learn and give sensible answers"""

import joblib
import pytest

MODELS = ["models/housebuilding_clef2025.joblib", "models/housebuilding.joblib"]

# lower case, as predict.py passes the text
HOUSEBUILDING = [
    "erection of 10 dwellinghouses",
    "erection of dwellinghouse",
    "erection of 24 flats with associated parking",
]
NOT_HOUSEBUILDING = [
    "installation of satellite dish",
    "change of use from shop to cafe",
    "erection of agricultural shed",
    "installation of replacement windows",
]


@pytest.mark.parametrize("path", MODELS)
def test_model_predicts_obvious_texts(path):
    model = joblib.load(path)
    prob = model["pipeline"].predict_proba(HOUSEBUILDING + NOT_HOUSEBUILDING)[:, 1]
    predicted = [int(p >= model["threshold"]) for p in prob]
    assert predicted == [1] * len(HOUSEBUILDING) + [0] * len(NOT_HOUSEBUILDING)
