# planning-classifier

Classifies new house building applications from planning application proposal text, and estimates how many new homes are proposed.

- **Stage 1, is it house building?** Traditional natural language processing (NLP) approach: A logistic regression classifier trained on labelled planning proposals, labelled by hand or by clef-flash (see [clef_labelling.md](clef_labelling.md)), using TF-IDF features based on unigrams, bigrams and sequences of three to five characters.
- **Stage 2, how many homes?** Regex rules in `n_homes.py`, which read the number from the proposal text. The result is mapped to 11 classes: `1` to `10` and `more than 10`.

## Setup

```
conda env create -f environment.yml
conda activate planning-classifier
```
## Folders
Recommend using the relative folders in the repository for input and output files:

| Folder | Contents | Tracked by git? |
|---|---|---|
| `inputs/` | Source planning data and labelled records | No |
| `models/` | Trained models and their metadata | Only `housebuilding.joblib` and `housebuilding.json` |
| `outputs/` | Predictions, out-of-fold predictions and validation errors | No |

## Usage

### Train

Prints cross-validation results, then fits on all labelled rows and saves the model. `--input` is the labelling spreadsheet, or a labels csv from `llm_label.py`.

```
python train.py --input inputs/planning.xlsx --oof-output outputs/train_oof.csv
```

Optional arguments are `--threshold`, `--folds` and `--seed`. The threshold is saved with the model. By default the model is written to `models/housebuilding_<YYYYmmdd_HHMMSS>.joblib` so each run creates a new file; use `--model-output` to choose a path. A `.json` file beside the model records the input file hash, row counts, CV metrics and library versions.

### Predict

```
python predict.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland.csv" --model models/housebuilding.joblib --output outputs/scotland_pred.csv
```
`models/housebuilding.joblib` is the initial model kept in git. Each `train.py` run creates a new datetime stamped joblib file, so after retraining set `--model` to the new file.

Predictions are only made on a subset of all planning application records. The filter used is specified in `config.py`. 

The filter keeps rows where `appl_desc_is` is one of `APPLICATION_TYPES` and `dev_desc_is` is one of `DEVELOPMENT_TYPES` or blank (see `config.py`). Use `--no-filter` to predict on every row. Other optional arguments are `--threshold`, `--text-col` and `--keep-cols`.

`predict.py` writes one row per application that passes the filter, with `pred_prob`, `is_housebuilding`, `n_homes`, `n_homes_class` and `n_homes_method`. The `n_homes` columns are blank where `is_housebuilding` is 0.

The same large site can appear in several applications (conditions, s42 and so on), so summing `n_homes` double counts.

### Validate

Compares a predictions file with another labelled copy of the same rows, joined on an ID column.

```
python validate.py --predictions outputs/scotland_pred.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --train-input inputs/planning.xlsx --errors-output outputs/validation_errors.csv
```

Prints stage 1 scores, a threshold table and stage 2 accuracy. `--train-input` adds scores that exclude text seen in training, use these as the headline stage 1 scores. The confusion matrix and threshold table always cover all rows. If your labels use other column names, set `--id-col`, `--label-col` and `--n-homes-col`.

The predictions file must include the predicted negatives, otherwise missed house building can't be counted.

### Labelling with clef-flash

`llm_label.py` labels proposals with [clef-flash](https://huggingface.co/Cloudflare/clef-flash), an open weight model run locally on a GPU. A year of applications takes about 30 minutes, so it gives far more training data than labelling by hand. [clef_labelling.md](clef_labelling.md) covers setting it up, labelling and training on the labels.

`llm_compare.py` scores a labels file against another labelled copy of the same rows.

### Analysis

`house_building.ipynb` explores the files written by the commands above, so run those first.

## Labels

- `planning.xlsx`: The rows manually checked and labelled.
- Labels csv from `llm_label.py`: one row per distinct proposal text, labelled by clef-flash.
- `..._Scotland_labelled.csv`: labelled by LLM from the proposal text, following the `planning.xlsx` examples as conventions. It wasn't used in training, but it is the currently available comparison for validate. Some of its rows have the same proposal text as the training data, so it isn't a fully independent test.
