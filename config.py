"""Shared settings and helpers for train.py, predict.py, validate.py and llm_label.py"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from n_homes import N_HOMES_CLASSES, estimate_n_homes, n_homes_class

# currently 0.25, prioritising recall over precision.
# validate.py prints these results in its threshold table
CLASSIFICATION_THRESHOLD = 0.25

# prediction filter, other application types such as non-material variations,
# listed building consents and pre-application notices are out of scope
APPLICATION_TYPES = [
    "Planning Permission",
    "Approval of Matters Specified in Conditions",
    "Planning Permission in Principle",
    "Planning Application",
    "Section 42 Variation",
]
DEVELOPMENT_TYPES = [
    "housing",
    "other development",
    "amsc under two months",
    "amsc under four months",
    "amsc",
    "business and industry",
]

# the question clef-flash answers for each proposal, see clef_labelling.md
# - instructions: the yes / no question, `proposal` is the proposal text
# - criteria: what a true and a false answer mean
# - type "noul": clef-flash answers with a probability of true
# Changing any word changes the cache key in llm_label.py, so every proposal is
# asked again. Test a change on dev rows first ("Changing the question" in
# clef_labelling.md). tests/test_cache_key.py then fails and its message gives the
# new KNOWN_KEY to paste into that file.
CLEF_QUESTION = {
    "type": "noul",
    "instructions": (
        "Does `proposal`, a Scottish planning application description, say that one or "
        "more permanent homes (house, dwelling, flat, residential development) will be "
        "created, rebuilt, or were approved but are not yet built? A permanent home is "
        "somewhere people live as their main residence, not a short-term let, serviced "
        "apartment, holiday let or other visitor accommodation."
    ),
    "criteria": {
        "true": (
            "The text itself mentions new, replacement, converted, subdivided or merged "
            "permanent homes, a plot or site for a house, or changes, conditions or "
            "renewals for homes not yet built."
        ),
        "false": (
            "The text mentions no new permanent home. This includes work to an existing "
            "home, conditions applications that do not mention homes, holiday lets and "
            "visitor accommodation, HMOs, care homes, student accommodation, annexes, "
            "caravans, section 75 obligations, garages, and non-residential development. "
            "An extension or alteration to an existing home is not a new home, even when "
            "it includes a change of use of land to garden ground, or of another building "
            "to form part of the existing home."
        ),
    },
}

# input .xlsx column names -> clean names
TRAINING_COLS = {
    "keyval": "keyval",
    "Proposal text": "proposal_text",
    "Status": "status",
    "Is it a housebulding application?": "is_housebuilding",
    "Number of homes this application relates to the creation of": "n_homes",
}


def build_pipeline():
    """
    Setup the model pipeline
    word and char tf-idf features and logistic regression classifier
    """
    word_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")
    char_tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)
    features = FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])
    classifier = LogisticRegression(C=10, max_iter=2000)

    return Pipeline([("features", features), ("classifier", classifier)])


def load_training(path):
    """Read the labelling spreadsheet, return manually checked rows with an ml_class col"""
    # skip first two rows and only the cols above, then rename them
    df = pd.read_excel(path, skiprows=2, usecols=list(TRAINING_COLS)).rename(
        columns=TRAINING_COLS
    )

    # make sure number of homes is integer, where text stored in this col just drop it
    df["n_homes"] = (
        pd.to_numeric(df["n_homes"], errors="coerce").astype("Int64").astype("string")
    )

    # convert all text to lower case, except the application id
    text_cols = df.select_dtypes(include=["object", "string"]).columns.drop("keyval")
    df[text_cols] = df[text_cols].apply(lambda s: s.str.lower())

    # just get the rows that have been checked manually
    checked = df[df["status"].str.contains("checked", regex=False, na=False)].copy()

    # binary ml class using the house building flag
    # any yes by reviewer is a positive, so:
    # yes but renewal
    # yes but change of use
    # yes but amendment
    # yes but app withdrawn ...etc
    checked["ml_class"] = (
        checked["is_housebuilding"]
        .str.contains("yes", regex=False, na=False)
        .astype(int)
    )
    return checked


def load_llm_labels(path):
    """Read a labels csv from llm_label.py, with the same keyval, proposal_text and
    ml_class cols as load_training"""
    df = pd.read_csv(path, usecols=["id", "text", "llm_label"])
    return pd.DataFrame(
        {
            "keyval": df["id"],
            "proposal_text": df["text"].str.lower(),
            "ml_class": df["llm_label"],
        }
    )


def load_labels(path):
    """Training labels from the labelling spreadsheet (xlsx) or a labels csv from
    llm_label.py"""
    if path.suffix == ".csv":
        return load_llm_labels(path)
    return load_training(path)


def seen_in_training(df, paths, id_col="keyval", text_col="proposal"):
    """True for rows of df that are in any of the training label files. Matches on the
    proposal text, ignoring case and spacing, and on the application id, as the text
    of an application can be edited after it was labelled"""

    def text_key(text):
        return text.fillna("").str.lower().str.split().str.join(" ")

    seen = pd.Series(False, index=df.index)
    for path in paths:
        train = load_labels(path)
        seen |= text_key(df[text_col]).isin(text_key(train["proposal_text"]))
        seen |= df[id_col].isin(train["keyval"].dropna())
    return seen


def filter_in_scope(df):
    """Rows passing the prediction filter, blank development types are kept
    as not all authorities fill in this col, blank application types are removed"""
    missing = [c for c in ("appl_desc_is", "dev_desc_is") if c not in df.columns]
    if missing:
        raise ValueError(
            f"Filter columns not in input: {', '.join(missing)}. "
            "Use --no-filter to predict on every row."
        )
    return df[
        df["appl_desc_is"].isin(APPLICATION_TYPES)
        & (df["dev_desc_is"].isin(DEVELOPMENT_TYPES) | df["dev_desc_is"].isna())
    ].copy()


def add_n_homes(frame, text_col):
    """add n_homes, n_homes_class and n_homes_method cols using the rules in n_homes.py"""
    est = frame[text_col].apply(estimate_n_homes)
    frame["n_homes"] = est.str[0].astype("Int64")
    frame["n_homes_class"] = pd.Categorical(
        frame["n_homes"].map(n_homes_class),
        categories=N_HOMES_CLASSES,
        ordered=True,
    )
    frame["n_homes_method"] = est.str[1]
    return frame


def binary_scores(y_true, y_pred):
    """precision / recall / f1 / accuracy of binary predictions"""
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
