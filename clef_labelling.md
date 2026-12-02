# Labelling with clef-flash

[clef-flash](https://huggingface.co/Cloudflare/clef-flash) is an open weight (Apache 2.0) model that answers a yes / no question with a probability. `llm_label.py` asks it, for each distinct proposal text, whether the application creates new permanent homes. The labels it writes are training data for the logistic regression in `train.py`.

clef-flash runs on the GPU with [llama.cpp](https://github.com/ggml-org/llama.cpp), in its own Docker container. Only the proposal text is sent to it, and nothing leaves the machine.

On a GPU with 8 GB of memory it labels about 5 texts a second, so a year of Scotland applications (about 9,600 distinct texts) takes about 30 minutes.

## What you need

- An NVIDIA GPU with at least 8 GB of memory.
- Docker with GPU access: Docker Desktop with WSL 2 on Windows, or the NVIDIA Container Toolkit on Linux. Check it with:

  ```
  docker run --rm --gpus all ubuntu nvidia-smi
  ```

- The conda environment from the README, or the devcontainer.
- About 7 GB of disk space for the model.

## 1. Download the model

Download `Clef-Flash-Q4_K_M.gguf` (6.7 GB) to `local_llm/models/`. Git ignores `local_llm/`. Q4_K_M is the largest size that fits in 8 GB of GPU memory.

```
mkdir -p local_llm/models
curl -L -o local_llm/models/Clef-Flash-Q4_K_M.gguf https://huggingface.co/ggml-org/Clef-Flash-GGUF/resolve/main/Clef-Flash-Q4_K_M.gguf
sha256sum local_llm/models/Clef-Flash-Q4_K_M.gguf
```

The checksum should be `eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e`.

If you use the devcontainer, don't rebuild it while the model is in the repo folder. Its Dockerfile copies the whole folder into the image.

## 2. Start the server

Run this on the host, replacing `<repo>` with the full path to this repo. The image is pinned to the llama.cpp build that was tested (b12888):

```
docker run -d --name clef-server --gpus all -p 127.0.0.1:8080:8080 -v "<repo>/local_llm/models:/models:ro" ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:4e6f259ed676341a95570fec504ca9d7402ae3fd265c3470afe7f7261112d0bb -m /models/Clef-Flash-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 4096 -np 1 -b 1024 -ub 1024
docker logs clef-server
```

The log should say all layers were offloaded to the GPU (for example `offloaded 33/33 layers to GPU`) and end with `listening on http://0.0.0.0:8080`. If only some layers are on the GPU, something else is using GPU memory.

clef-flash has to read each proposal in one batch, so `-b 1024 -ub 1024` allows proposals of up to 1,024 tokens, question included. The longest proposal seen so far came to 813. If a run stops with `input (N tokens) is too large to process`, restart the server with larger `-b` and `-ub`.

Stop the server with `docker rm -f clef-server`.

### From the devcontainer

Inside the devcontainer, `127.0.0.1` is the devcontainer itself, so it can't reach the server that way. Put both containers on a private network instead:

```
docker network create clef
docker run -d --name clef-server --gpus all --network clef -v ... (the rest as above, without -p)
docker ps --format "{{.Names}}  {{.Image}}"
docker network connect clef <devcontainer name, its image starts with vsc->
```

Then add `--server http://clef-server:8080` to the `llm_label.py` commands below.

## 3. Label

```
python llm_label.py --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_2025.csv" --output outputs/clef_2025.csv
```

- Only rows passing the prediction filter in `config.py` are labelled, as for `predict.py`. Use `--no-filter` to label every row.
- The output has one row per distinct proposal text: `id` (the `keyval` of the first row with that text), `text`, `llm_prob` (the probability of yes), `llm_label` (1 when `llm_prob` is 0.5 or more), `model` and `host`.
- Answers are cached in `outputs/llm_cache.jsonl`. If a run stops, the same command carries on where it left off, and texts labelled before are never asked again.
- The cache key includes the model file and `QUESTION` in `llm_label.py`. Changing the question means every text is asked again.

Add `--dry-run` to see the row counts and an example request without a server.

## 4. Train

```
python train.py --input outputs/clef_2025.csv --model-output models/housebuilding_clef2025.joblib --oof-output outputs/train_oof_clef2025.csv
```

`train.py` takes the labels csv in place of `planning.xlsx`, with the same features, settings and threshold. Its cross-validation scores measure agreement with clef-flash's labels.

Then predict and validate as in the README, with `--model models/housebuilding_clef2025.joblib`.

## Removing it

```
docker rm -f clef-server
docker network rm clef
docker rmi ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:4e6f259ed676341a95570fec504ca9d7402ae3fd265c3470afe7f7261112d0bb
```

Then delete `local_llm/`. Skip `docker network rm` if you didn't create the network.
