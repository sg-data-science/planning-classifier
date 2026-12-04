# Labelling with clef-flash

The logistic regression in `train.py` is only as good as its training data. The hand-labelled set (`planning.xlsx`) has about 1,300 rows labelled by humans. [clef-flash](https://huggingface.co/Cloudflare/clef-flash) can be used to create more labelled data. From testing, a logistic regression model trained on the larger set of labelled data using clef-flash can classify new applications more accurately than one trained on just the manual labels.

This page covers setting up clef-flash, labelling a year of applications, and training and checking a model on the labels.

## How it works

```
llm_label.py  --- proposal text --->  llama.cpp server running clef-flash
              <--- probability -----
     |
     v
labels csv  --->  train.py  --->  model  --->  predict.py / validate.py
```

- [clef-flash](https://huggingface.co/Cloudflare/clef-flash) is an open weight model (Apache 2.0 licence) that answers a yes / no question with a probability. It can run locally with [llama.cpp](https://github.com/ggml-org/llama.cpp). Nothing is sent over the internet.
- `llm_label.py` sends it one question per distinct proposal text. The question is `CLEF_QUESTION` in `config.py`: does the proposal say that one or more permanent homes will be created, rebuilt, or were approved but not yet built? Lets, serviced apartments and other visitor accommodation don't count. Only the proposal text is sent, nothing else from the row.
- A probability of 0.5 or more is labelled 1 (house building).
- The labels are the model's reading of the text and nobody checks them. They follow the same conventions as the hand labels but aren't perfect, so check a sample (step 4).

### Why llama.cpp

clef-flash is downloaded from Hugging Face as a 4-bit quantised GGUF file (6.7 GB) and run with llama.cpp, an open-source inference server. This lets it run on a standard Windows laptop CPU (about 5 seconds per proposal) or a modest 8 GB GPU (a year of applications in about 30 minutes), with no PyTorch or GPU drivers needed for the CPU route. llama.cpp runs as a local server, so the labelling script only sends it text and reads back a probability, and no data leaves the machine. The model file is checked against a published checksum, and the instructions fix the llama.cpp version used (a fixed release for Windows CPU, a fixed Docker image for GPU). This means running the same route again gives the same labels. The CPU and GPU routes can differ very slightly, so a few proposals near the threshold may get a different label.

## Choose how to run it

| | Option A: Windows, CPU only | Option B: Docker with an NVIDIA GPU |
|---|---|---|
| You need | Windows, the conda environment from the README, 16 GB of RAM | An NVIDIA GPU with 8 GB of memory, Docker with GPU access |
| Speed | About 5 seconds per proposal. A year takes 12 to 16 hours. | About 0.2 seconds per proposal. A year takes about 30 minutes. |
| Best for | Trying it out, small batches, or an overnight run | Labelling a year or more |

Both options run the same model file with the same settings, so the labels match closely (see [Why llama.cpp](#why-llamacpp)). Labelling can be stopped and restarted at any time without losing work, so a long CPU run can be split over several sessions.

Commands below run from the repo folder. Windows commands are for PowerShell.

## 1. Download the model (both options)

`Clef-Flash-Q4_K_M.gguf` is 6.7 GB. It goes in `local_llm/models/`, which git ignores.

Windows (PowerShell):

```
New-Item -ItemType Directory -Force local_llm\models
curl.exe -L -o local_llm\models\Clef-Flash-Q4_K_M.gguf https://huggingface.co/ggml-org/Clef-Flash-GGUF/resolve/main/Clef-Flash-Q4_K_M.gguf
Get-FileHash local_llm\models\Clef-Flash-Q4_K_M.gguf
```

Linux or WSL:

```
mkdir -p local_llm/models
curl -L -o local_llm/models/Clef-Flash-Q4_K_M.gguf https://huggingface.co/ggml-org/Clef-Flash-GGUF/resolve/main/Clef-Flash-Q4_K_M.gguf
sha256sum local_llm/models/Clef-Flash-Q4_K_M.gguf
```

The checksum should be `EEF2968C238A80D49D340430F22410EA3DB9934AD1C6FDB233A503CBF9A9B54E`. Upper or lower case doesn't matter. If it differs, the download is incomplete: delete the file and download it again.

Use this file, not another size such as Q8_0. Each file gives slightly different answers, and these instructions were tested with Q4_K_M.

## 2. Start the server

Follow option A or option B. The server has to keep running while you label.

### Option A: Windows, CPU only

**Download llama.cpp (once).** Get the Windows CPU build, tested with build b12894, and unzip it to `local_llm/llama.cpp/`:

```
New-Item -ItemType Directory -Force local_llm\llama.cpp
curl.exe -L -o local_llm\llama-cpu.zip https://github.com/ggml-org/llama.cpp/releases/download/b12894/llama-b12894-bin-win-cpu-x64.zip
Expand-Archive local_llm\llama-cpu.zip -DestinationPath local_llm\llama.cpp
```

**Start the server.** Open a new PowerShell window in the repo folder and leave it open while you label:

```
local_llm\llama.cpp\llama-server.exe -m local_llm\models\Clef-Flash-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096 -np 1 -b 1024 -ub 1024 -t $env:NUMBER_OF_PROCESSORS
```

- It's ready when the window shows `decision model type: clef` and then `listening on http://127.0.0.1:8080`.
- `-t` is the number of CPU threads. Fewer than all of them is noticeably slower.
- `--host 127.0.0.1` means only this machine can reach the server.
- Windows may ask whether to allow `llama-server.exe` through the firewall. It only listens on this machine, so you can cancel.
- To stop the server, press Ctrl+C in its window.

The labelling commands below need no `--server` with this option, because `http://127.0.0.1:8080` is the default.

If the machine has an NVIDIA GPU but no Docker, the CUDA build of llama.cpp from the same release page should work in place of the CPU build, with the same command. This hasn't been tested.

### Option B: Docker with an NVIDIA GPU

You need Docker Desktop with WSL 2 on Windows, or the NVIDIA Container Toolkit on Linux. Check the GPU is visible to Docker:

```
docker run --rm --gpus all ubuntu nvidia-smi
```

The server runs in its own container, started from a host terminal. On Windows that's a WSL terminal, not the VS Code terminal inside the devcontainer, which has no Docker. The server joins a private Docker network called `clef`, and its port is also published to the host. So the same server works whether `llm_label.py` runs on the host or in the devcontainer.

**Start it.** In a host terminal, `cd` to the repo folder (in WSL, something like `/mnt/x/.../planning-classifier`), then run:

```
docker network create clef
docker rm -f clef-server
docker run -d --name clef-server --gpus all --network clef -p 127.0.0.1:8080:8080 -v "$(pwd)/local_llm/models:/models:ro" ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:4e6f259ed676341a95570fec504ca9d7402ae3fd265c3470afe7f7261112d0bb -m /models/Clef-Flash-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 4096 -np 1 -b 1024 -ub 1024
docker logs -f clef-server
```

- `network create` says the network already exists after the first time. That's fine.
- `rm -f` removes an old server, if there is one. On a first run it prints `No such container`, which is also fine.
- `$(pwd)` has to be the repo folder. In PowerShell use `${PWD}` instead.
- The image is pinned to the llama.cpp build that was tested (b12888).

Wait for the log to show `offloaded 33/33 layers to GPU` (all layers on the GPU) and then `listening on http://0.0.0.0:8080`. Then press Ctrl+C, which stops following the log but leaves the server running. If only some layers are on the GPU, something else is using GPU memory. Close it and run the commands again.

**Connect the devcontainer.** Skip this if `llm_label.py` runs on the host. VS Code gives the devcontainer a random name, and its image starts with `vsc-`:

```
docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Networks}}"
docker network connect clef <devcontainer name>
```

This only has to be done once. It lasts across restarts of both containers, until the devcontainer is rebuilt.

From the devcontainer, the server is `http://clef-server:8080`, not `http://127.0.0.1:8080`: the port is published on the host, and 127.0.0.1 inside the devcontainer is the devcontainer itself. The devcontainer sets `CLEF_SERVER=http://clef-server:8080`, and `llm_label.py` and the check in step 3 use it, so the commands below work as written in the devcontainer and on the host. Check it with `echo $CLEF_SERVER`. If that prints nothing, the devcontainer was built before this setting was added: run `export CLEF_SERVER=http://clef-server:8080` in each new terminal until it's next rebuilt.

**After a reboot**, `docker start clef-server` brings the server back with the same settings. Stop it with `docker rm -f clef-server`.

## 3. Check the server (both options)

```
python -c "import os, urllib.request, json; d = json.load(urllib.request.urlopen(os.environ.get('CLEF_SERVER', 'http://127.0.0.1:8080') + '/props')); print('slots', d['total_slots'], 'n_ctx', d['default_generation_settings']['n_ctx'])"
```

This should print `slots 1 n_ctx 4096`.

## 4. Label

First label a small sample. This shows the speed on your machine and lets you check the answers before a long run:

```
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_2025.csv" --sample 20 --output outputs/clef_sample.csv
```

Then label everything:

```
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_2025.csv" --output outputs/clef_2025.csv
```

- **What's labelled:** only rows passing the prediction filter in `config.py`, as for `predict.py`. Use `--no-filter` to label every row. Each distinct proposal text is labelled once. `--dry-run` prints the counts without a server.
- **Progress:** printed at least once a minute, with the time per text and the time left.
- **Stopping and resuming:** every answer is saved in `outputs/llm_cache.jsonl` as soon as it arrives. If a run stops, or you stop it with Ctrl+C, run the same command again and it carries on. The sample's answers are reused too. Keep the cache file: it means no proposal is ever asked twice, across files and years.
- **Output:** one row per distinct proposal text, with these columns:
  - `id`, the `keyval` of the first row with that text;
  - `text`;
  - `llm_prob`, clef-flash's probability of house building;
  - `llm_label`, 1 when `llm_prob` is 0.5 or more;
  - `model` and `host`, the model and the model file.

**Check a sample.** Open the output, sort by `llm_prob`, and read some rows near 0.5, where clef-flash is least sure, and some confident ones. Mistakes there show up in the trained model too.

## 5. Train

```
python train.py --input outputs/clef_2025.csv --model-output models/housebuilding_clef2025.joblib --oof-output outputs/train_oof_clef2025.csv
```

`train.py` accepts the labels csv in place of `planning.xlsx`, and uses the same features, settings and threshold (0.25 by default, which favours finding house building over avoiding false alarms). The cross-validation scores it prints measure how well the model reproduces clef-flash's labels, not how accurate it is. Step 6 measures that.

## 6. Predict and validate

Use the new model in the usual commands from the README:

```
python predict.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland.csv" --model models/housebuilding_clef2025.joblib --output outputs/scotland_pred_clef2025.csv
python validate.py --predictions outputs/scotland_pred_clef2025.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --train-input outputs/clef_2025.csv --errors-output outputs/validation_errors_clef2025.csv
```

For a fair score, validate against labels that weren't made by clef-flash, on applications from a different year to the training year. `--train-input` adds scores that leave out proposals the model was trained on.

## Changing the question

To change what counts as house building, edit `CLEF_QUESTION` in `config.py`. This means every proposal is asked again, because answers are cached against the exact question. When you run `pytest`, `tests/test_cache_key.py` fails as a reminder that the cached answers no longer apply. Its message gives the new key: copy it into `KNOWN_KEY` at the top of that file and the test passes again.

Test a new wording on a small labelled set before relabelling a year:

- `--split dev` labels a fixed fifth of the texts. Keep the rest for a final check.
- `llm_compare.py` scores the result against labels you trust:

```
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --exclude-train inputs/planning.xlsx --split dev --output outputs/clef_dev.csv
python llm_compare.py --llm outputs/clef_dev.csv --labels "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_labelled.csv" --disagreements-output outputs/clef_dev_disagreements.csv
```

The disagreements file lists the proposals where clef-flash and the labels differ, most confident first.

## Problems

| What you see | Cause | Fix |
|---|---|---|
| `No llama.cpp server at http://127.0.0.1:8080` in the devcontainer | `CLEF_SERVER` isn't set, so it's looking in the devcontainer itself | `export CLEF_SERVER=http://clef-server:8080` (step 2, "Connect the devcontainer") |
| `No llama.cpp server at http://...` | The server isn't running, or the url is wrong | Start the server (step 2), or check `--server` or `CLEF_SERVER` |
| `Connection refused`, or HTTP 503 | The server is still loading the model | Wait for `listening on` in the server window or `docker logs clef-server` |
| `slots` or `n_ctx` not `1` and `4096` | The server was started with other settings | Stop it and start it again with the command in step 2 |
| `input (N tokens) is too large to process` | A proposal plus the question is longer than one batch (1,024 tokens) | Start the server with larger `-b` and `-ub`, e.g. 2048 |
| `Temporary failure in name resolution` in the devcontainer | `clef-server` or the devcontainer isn't on the `clef` network | `docker network connect clef clef-server`, or `docker network connect clef <devcontainer name>` |
| Option B: fewer than 33/33 layers on the GPU | Something else is using GPU memory | Close it and restart the server |
| Option A: much slower than 5 s per proposal | Other programs are using the CPU, or `-t` is low | Close them, check `-t` |

`-b 1024 -ub 1024` lets clef-flash read each proposal in one batch, up to 1,024 tokens with the question. The longest proposal so far came to 813. `-c 4096 -np 1` gives the whole context to one request at a time. More at once is no faster.

## Removing it

Option A: stop the server, then delete `local_llm/`.

Option B: run these on the host, then delete `local_llm/`:

```
docker rm -f clef-server
docker network rm clef
docker rmi ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:4e6f259ed676341a95570fec504ca9d7402ae3fd265c3470afe7f7261112d0bb
```
