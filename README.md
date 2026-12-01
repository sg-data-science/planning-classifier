# planning-classifier

Classifies new house building applications from planning application proposal text, and estimates how many new homes are proposed.

- **Stage 1, is it house building?** Traditional natural language processing (NLP) approach: A logistic regression classifier trained on manually labelled planning proposals, using TF-IDF features based on unigrams, bigrams and sequences of three to five characters.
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

Prints cross-validation results, then fits on all checked rows and saves the model.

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

### LLM labelling test

Tests whether [clef-flash](https://huggingface.co/Cloudflare/clef-flash), an open weight (Apache 2.0) decision model hosted on OpenRouter, could label `is_housebuilding`. Copy `.env.example` to `.env` and add your OpenRouter key (`.env` is not tracked by git).

`llm_label.py` asks one yes / no question per distinct proposal text and saves the probability of yes. The question is `QUESTION` in `llm_label.py`. Only the proposal text is sent. Answers are cached in `outputs/llm_cache.jsonl`, so a stopped run resumes without paying again. Add `--dry-run` for row counts and a rough cost without any requests.

```
# 1. dev rows: adjust QUESTION using these only, then repeat
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx --split dev --sample 400 --output outputs/llm_dev.csv
python llm_compare.py --llm outputs/llm_dev.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --model models/housebuilding.joblib --disagreements-output outputs/llm_dev_disagreements.csv

# 2. test rows: once, when QUESTION is final
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx --split test --sample 1500 --output outputs/llm_test.csv
python llm_compare.py --llm outputs/llm_test.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --model models/housebuilding.joblib --disagreements-output outputs/llm_test_disagreements.csv

# 3. against the manual labels, on every row
python llm_label.py --input inputs/planning.xlsx --output outputs/llm_manual.csv
python llm_compare.py --llm outputs/llm_manual.csv --labels inputs/planning.xlsx --oof outputs/train_oof.csv --disagreements-output outputs/llm_manual_disagreements.csv
```

The scores are agreement with the reference labels. The Scotland labels are also from an LLM, so use `adjudicated_label` in the disagreements file to record which one is right.

`--model` takes other OpenRouter decision models and `--host` the provider that serves them. One host is always pinned, as answers differ slightly between hosts. Before training on any model's labels, check the terms of the model and of the host. For example TypeSafe's [customer agreement](https://typesafe.ai/legal/mca) section 2.3(b), for Jev, restricts using output to train a model to imitate it.

#### Running clef-flash locally (optional)

[llama.cpp](https://github.com/ggml-org/llama.cpp) can run clef-flash on this machine instead of OpenRouter. No key is needed, and proposals stay on the machine. Everything lives in `local_llm/`, which git ignores. To remove it, delete that folder and stop passing `--local`.

1. Download a CPU build of llama.cpp (`llama-<build>-bin-win-cpu-x64.zip` from the [releases](https://github.com/ggml-org/llama.cpp/releases), b12894 was tested) and unzip it to `local_llm/llama.cpp/`.
2. Download `Clef-Flash-Q8_0.gguf` (9.7 GB) from [ggml-org/Clef-Flash-GGUF](https://huggingface.co/ggml-org/Clef-Flash-GGUF) to `local_llm/models/`. `Clef-Flash-Q4_K_M.gguf` (6.7 GB) was only 25% faster, with more loss.
3. Start the server and leave it running:

```
local_llm/llama.cpp/llama-server.exe -m local_llm/models/Clef-Flash-Q8_0.gguf --host 127.0.0.1 --port 8080 -c 2048 -t 8 -np 1
```

4. Add `--local` to any `llm_label.py` command above, for example:

```
python llm_label.py --local --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx --split dev --sample 20 --output outputs/llm_local_dev.csv
```

`-t 8` uses all 8 logical processors (4 threads was 40% slower). One request at a time is as fast as several, so `--local` sends one at a time.

On this 4 core server it took about 5.3 seconds per text, so about 2 hours for the 1,488 dev texts and about 12 hours for all 8,457.

Local answers are cached separately for each model file. They are not the same as Cloudflare's, which used 174 more input tokens per text, so score the local model on its own before using its labels.

##### On a machine with a GPU

Reading a proposal is heavy arithmetic, which a GPU does much faster than this CPU. llama.cpp uses the GPU when you download a GPU build, and nothing else changes:

- NVIDIA: `llama-<build>-bin-win-cuda-12.4-x64.zip` plus `cudart-llama-bin-win-cuda-12.4-x64.zip`, unzipped into the same folder (`cuda-13.5` for recent drivers).
- AMD or Intel, or if CUDA gives trouble: `llama-<build>-bin-win-vulkan-x64.zip`.
- Linux: build from source, or use the `ghcr.io/ggml-org/llama.cpp:server-cuda` docker image.

With 8 GB of GPU memory, use `Clef-Flash-Q4_K_M.gguf` (6.7 GB), which fits entirely. `Clef-Flash-Q8_0.gguf` (9.7 GB) does not fit: llama.cpp then puts the layers that fit on the GPU and runs the rest on the CPU, which is slower. Check the start-up log for `offloaded N/N layers to GPU`.

Q4_K_M answers are cached apart from Q8_0's and will differ slightly, so score Q4_K_M on dev before using its labels.

To use it from this machine, start the server on the GPU machine so it listens on the network, with a key:

```
llama-server.exe -m Clef-Flash-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 2048 -np 4 --api-key <a long random key>
```

Then add `LLAMA_API_KEY=<the same key>` to `.env` here, and give `--local` the GPU machine's address with more requests at once:

```
python llm_label.py --local http://<gpu machine>:8080 --workers 4 --input ...
```

The proposal texts then cross the network to that machine, and the key is sent unencrypted, so only do this on a trusted network. Or clone the repo on the GPU machine, copy `inputs/` across (git does not hold the data), and run both there, with no key needed:

```
local_llm/llama.cpp/llama-server.exe -m local_llm/models/Clef-Flash-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 2048 -np 4
python llm_label.py --local --workers 4 --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx --split dev --output outputs/llm_local_dev.csv
python llm_compare.py --llm outputs/llm_local_dev.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --model models/housebuilding.joblib --disagreements-output outputs/llm_local_dev_disagreements.csv
```

### Analysis

`house_building.ipynb` explores the files written by the commands above, so run those first.

## Labels

- `planning.xlsx`: The rows manually checked and labelled. These are the training data.
- `..._Scotland_labelled.csv`: labelled by LLM from the proposal text, following the `planning.xlsx` examples as conventions. It wasn't used in training, but it is the currently available comparison for validate. Some of its rows have the same proposal text as the training data, so it isn't a fully independent test.
