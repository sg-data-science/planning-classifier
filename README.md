# planning-classifier

Classifies new house building applications from planning application proposal text, and estimates how many new homes are proposed.

- **Stage 1, is it house building?** Traditional natural language processing (NLP) approach: A logistic regression classifier trained on labelled planning proposals, using TF-IDF features based on unigrams, bigrams and sequences of three to five characters. You can train the classifier using the hand-labelled records in a spreadsheet, or also use clef-flash, an open-weight model you can run locally, to label a full year's worth of planning applications. In our tests, the classifier was more accurate when trained on the clef-flash labels. See Labelling with clef-flash.
- **Stage 2, how many homes?** Regex rules in `n_homes.py`, which read the number from the proposal text. The result is mapped to 11 classes: `1` to `10` and `more than 10`.

## Setup

```
conda env create -f environment.yml
conda activate planning-classifier
```

Or open the repo in VS Code and reopen it in the devcontainer (`.devcontainer/`), which has the same packages.

## Folders
Recommend using the relative folders in the repository for input and output files:

| Folder | Contents | Tracked by git? |
|---|---|---|
| `inputs/` | Source planning data and labelled records | No |
| `models/` | Trained models and their metadata | Only the two models below |
| `outputs/` | Predictions, out-of-fold predictions, validation errors, clef-flash labels and their cache (`llm_cache.jsonl`) | No |
| `local_llm/` | The clef-flash model file and llama.cpp, only if you label with clef-flash | No |

## Usage

### Train

Prints cross-validation results, then fits on all labelled rows and saves the model. `--input` is the labelling spreadsheet, or a labels csv from `llm_label.py`:

```
python train.py --input inputs/planning.xlsx --oof-output outputs/train_oof.csv
python train.py --input outputs/clef_2025.csv --model-output models/housebuilding_clef2025.joblib --oof-output outputs/train_oof_clef2025.csv
```

The second line is how `models/housebuilding_clef2025.joblib` was made, see [Labelling with clef-flash](#labelling-with-clef-flash) for creating `outputs/clef_2025.csv`.

Optional arguments are `--threshold`, `--folds` and `--seed`. The threshold is saved with the model. By default the model is written to `models/housebuilding_<YYYYmmdd_HHMMSS>.joblib` so each run creates a new file; use `--model-output` to choose a path. A `.json` file beside the model records the input file hash, row counts, CV metrics and library versions.

### Predict

```
python predict.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland.csv" --model models/housebuilding_clef2025.joblib --output outputs/scotland_pred.csv
```

Two trained models are kept in git:

| Model | Trained on | Use |
|---|---|---|
| `models/housebuilding_clef2025.joblib` | 9,616 distinct proposals from 2025, labelled by clef-flash | Recommended, more accurate on new applications |
| `models/housebuilding.joblib` | About 1,300 hand-labelled rows in `planning.xlsx` | The original model, kept for comparison |

The `.json` beside each model records what it was trained on, including a checksum of the training file, and its cross-validation scores. The training files themselves are not in git. Each `train.py` run creates a new datetime stamped joblib file unless you give `--model-output`, so after retraining set `--model` to the new file.

Predictions are only made on a subset of all planning application records. The filter used is specified in `config.py`. 

The filter keeps rows where `appl_desc_is` is one of `APPLICATION_TYPES` and `dev_desc_is` is one of `DEVELOPMENT_TYPES` or blank (see `config.py`). Use `--no-filter` to predict on every row. Other optional arguments are `--threshold`, `--text-col` and `--keep-cols`.

`predict.py` writes one row per application that passes the filter, with `pred_prob`, `is_housebuilding`, `n_homes`, `n_homes_class` and `n_homes_method`. The `n_homes` columns are blank where `is_housebuilding` is 0.

The same large site can appear in several applications (conditions, s42 and so on), so summing `n_homes` double counts.

### Validate

Compares a predictions file with another labelled copy of the same rows, joined on an ID column.

```
python validate.py --predictions outputs/scotland_pred.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --train-input outputs/clef_2025.csv --errors-output outputs/validation_errors.csv
```

Prints stage 1 scores, a threshold table and stage 2 accuracy. `--train-input` adds scores that exclude text seen in training, use these as the headline stage 1 scores. Give it the file the model was trained on: `outputs/clef_2025.csv` for the clef-flash model, `inputs/planning.xlsx` for the hand-label model. Leave it out if you don't have that file. The confusion matrix and threshold table always cover all rows. If your labels use other column names, set `--id-col`, `--label-col` and `--n-homes-col`.

To compare models trained on different labels, give `--exclude-train` every training file. Applications in any of them are left out of all the scores and the errors file, so each model is scored on the same rows that neither has seen. It matches on `keyval` as well as the proposal text, because the text of some hand-labelled applications was edited later:

```
python validate.py --predictions outputs/scotland_pred_clef2025.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx outputs/clef_2025.csv --errors-output outputs/validation_errors_clef2025.csv
```

The predictions file must include the predicted negatives, otherwise missed house building can't be counted.

### Analysis

`house_building.ipynb` compares the same logistic regression trained on hand labels and on clef-flash labels. Its first cells run the commands above, and say which dataset each one uses.

## Labelling with clef-flash

Manual labelling takes staff time. The original `planning.xlsx` only has around 1,300 human-labelled rows. `llm_label.py` uses [clef-flash](https://huggingface.co/Cloudflare/clef-flash), an open-weight Apache 2.0 model that runs locally, to label a much larger set of applications.

We can train the logistic regression on far more examples. In testing, a model trained on the clef-flash labels performs better (~F1 +0.05) on new applications than one trained on the smaller set of hand labels.

clef-flash runs on a normal Windows CPU at about 5 seconds per proposal. This means a year's worth of ~10K proposals (after applying the `config.py` filter) will take about 14 hours left running.  On a modest NVIDIA 8-GB VRAM GPU the same task takes about 30 minutes. `clef_labelling.md` explains how to run it and use the resulting labels to train and validate the model.

The question clef-flash is asked for each proposal, which defines what counts as house building, is `CLEF_QUESTION` in `config.py`.

`llm_compare.py` can also compare two sets of labels for the same proposals. For example, this can be used to see whether changing the question given to clef-flash improves the labelling.

## Labelled datasets

- `planning.xlsx`: The rows manually checked and labelled.
- Labels csv from `llm_label.py`: one row per distinct proposal text, labelled by clef-flash with a probability (`llm_prob`) and a 0/1 label (`llm_label`). Nobody checks them, see [clef_labelling.md](clef_labelling.md).
- `..._Scotland_labelled.csv`: labelled by LLM from the proposal text, following the `planning.xlsx` examples as conventions. It wasn't used in training, but it is the currently available comparison for validate. Some of its rows have the same proposal text as the training data, so it isn't a fully independent test.

## Checks

```
ruff check .
ruff format --check .
pytest
```

The tests in `tests/` cover the number of homes rules, the prediction filter, the committed models and the clef-flash cache key. They need no data files or clef-flash server. GitHub runs the same checks on every pull request and push to main (`.github/workflows/checks.yml`).

If you deliberately change `CLEF_QUESTION` in `config.py`, `tests/test_cache_key.py` fails, because the old cached answers will no longer be used. The failure message gives the new key: copy it into `KNOWN_KEY` at the top of that file.
