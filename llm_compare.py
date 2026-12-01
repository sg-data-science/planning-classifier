"""Compare labels from llm_label.py with a reference copy of the same rows

The reference is either a labelled csv or the labelling spreadsheet (xlsx). Scores say how
well they agree with the reference, they are only accuracy if the reference is right.
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from config import binary_scores, load_training
from llm_label import normalise

SWEEP_THRESHOLDS = [0.1, 0.25, 0.3, 0.5, 0.7, 0.75, 0.9]
REVIEW_BAND = (0.3, 0.7)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llm", required=True, type=Path, help="csv written by llm_label.py"
    )
    parser.add_argument(
        "--labels",
        required=True,
        type=Path,
        help="reference labels, labelled csv or training spreadsheet (xlsx)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="LLM probability counted as housebuilding (default: %(default)s)",
    )
    parser.add_argument("--id-col", default="keyval", help="default: %(default)s")
    parser.add_argument(
        "--label-col", default="is_housebuilding", help="default: %(default)s"
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="joblib from train.py, also scores it on the same rows. Not for a "
        "spreadsheet reference, those rows trained it, use --oof",
    )
    parser.add_argument(
        "--oof",
        type=Path,
        help="out-of-fold csv from train.py, for a spreadsheet reference",
    )
    parser.add_argument(
        "--disagreements-output",
        type=Path,
        help="optional csv of rows where LLM and the reference differ, to adjudicate",
    )
    return parser.parse_args()


def load_joined(args):
    """LLM rows joined with the reference, adding a label col"""
    llm = pd.read_csv(args.llm)
    if args.labels.suffix == ".xlsx":
        ref = load_training(args.labels)
        # some texts were labelled more than once, any yes makes the text a yes
        ref = ref.assign(text_key=ref["proposal_text"].map(normalise))
        ref = ref.groupby("text_key")["ml_class"].max().rename("label").reset_index()
        joined = llm.assign(text_key=llm["text"].map(normalise)).merge(
            ref, on="text_key", validate="one_to_one"
        )
        joined = joined.drop(columns="text_key")
    else:
        ref = pd.read_csv(args.labels, low_memory=False)
        missing = [c for c in (args.id_col, args.label_col) if c not in ref.columns]
        if missing:
            sys.exit(f"Columns not in {args.labels}: {', '.join(missing)}")
        ref = ref[[args.id_col, args.label_col]].set_axis(["id", "label"], axis=1)
        joined = llm.merge(ref, on="id", validate="one_to_one")

    if len(joined) < len(llm):
        sys.exit(f"{len(llm) - len(joined)} LLM rows have no label in {args.labels}")
    if joined["label"].isna().any():
        sys.exit(f"{joined['label'].isna().sum()} rows have a blank label")
    joined["label"] = joined["label"].astype(int)
    joined["llm_label"] = (joined["llm_prob"] >= args.threshold).astype(int)
    return joined


def add_baseline(joined, args):
    """Add logistic regression predictions as lr_label, where asked for"""
    if args.model and args.labels.suffix == ".xlsx":
        sys.exit("--model was trained on these rows, use --oof for a fair comparison")
    if args.model:
        model = joblib.load(args.model)
        prob = model["pipeline"].predict_proba(joined["text"].str.lower())[:, 1]
        joined["lr_prob"] = prob
        joined["lr_label"] = (prob >= model["threshold"]).astype(int)
    elif args.oof:
        oof = pd.read_csv(args.oof)
        oof["text_key"] = oof["proposal_text"].map(normalise)
        oof = oof.groupby("text_key")[["pred_prob", "pred"]].max()
        keys = joined["text"].map(normalise)
        joined["lr_prob"] = keys.map(oof["pred_prob"])
        joined["lr_label"] = keys.map(oof["pred"])
        if joined["lr_label"].isna().any():
            sys.exit(f"Some rows are not in {args.oof}, rerun train.py --oof-output")
    return joined


def scores(y_true, y_pred):
    return {
        **binary_scores(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "false_positives": int(((y_pred == 1) & (y_true == 0)).sum()),
        "false_negatives": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def print_report(df, args):
    print(f"Rows: {len(df)}, reference positive: {df['label'].sum()}\n")

    columns = {"llm": scores(df["label"], df["llm_label"])}
    if "lr_label" in df:
        columns["logistic regression"] = scores(df["label"], df["lr_label"])
    print("Agreement with the reference labels")
    # one row per labeller, so counts and scores keep their own formats
    print(pd.DataFrame(columns).T.convert_dtypes().round(4).T.to_string())

    if "lr_label" in df:
        llm_right = df["llm_label"] == df["label"]
        lr_right = df["lr_label"] == df["label"]
        print(
            f"\nOnly LLM agrees: {(llm_right & ~lr_right).sum()}, "
            f"only logistic regression agrees: {(~llm_right & lr_right).sum()}, "
            f"neither agrees: {(~llm_right & ~lr_right).sum()}"
        )

    print("\nLLM confusion matrix")
    print(
        pd.DataFrame(
            confusion_matrix(df["label"], df["llm_label"], labels=[0, 1]),
            index=["reference: not housebuilding", "reference: housebuilding"],
            columns=["llm: not housebuilding", "llm: housebuilding"],
        ).to_string()
    )

    sweep = []
    for threshold in SWEEP_THRESHOLDS:
        pred = (df["llm_prob"] >= threshold).astype(int)
        sweep.append({"threshold": threshold, **scores(df["label"], pred)})
    print("\nLLM at other thresholds")
    print(pd.DataFrame(sweep).round(4).to_string(index=False))

    low, high = REVIEW_BAND
    unsure = df["llm_prob"].between(low, high, inclusive="left")
    print(f"\nLLM unsure ({low} to {high}): {unsure.sum()} ({unsure.mean():.1%})")
    sure = df[~unsure]
    if len(sure):
        agree = ((sure["llm_prob"] >= high).astype(int) == sure["label"]).mean()
        print(f"Agreement on the rest: {agree:.2%}")

    bins = pd.cut(df["llm_prob"], [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1], include_lowest=True)
    print("\nCalibration, share of reference positives in each band of LLM probability")
    print(
        df.groupby(bins, observed=True)
        .agg(
            rows=("label", "size"),
            mean_prob=("llm_prob", "mean"),
            positive=("label", "mean"),
        )
        .round(3)
        .to_string()
    )


def write_disagreements(df, path):
    """Most confident LLM disagreements first, with a blank col to adjudicate"""
    out = df[df["llm_label"] != df["label"]].copy()
    out["adjudicated_label"] = ""
    out["llm_margin"] = (out["llm_prob"] - 0.5).abs()
    out = out.sort_values("llm_margin", ascending=False)
    cols = ["id", "text", "adjudicated_label", "label", "llm_label", "llm_prob"]
    cols += [c for c in ("lr_label", "lr_prob") if c in out]
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel reads it properly
    out[cols].to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\nWrote {len(out)} disagreements to {path}")


def main():
    args = parse_args()
    df = add_baseline(load_joined(args), args)
    print_report(df, args)
    if args.disagreements_output:
        write_disagreements(df, args.disagreements_output)


if __name__ == "__main__":
    main()
