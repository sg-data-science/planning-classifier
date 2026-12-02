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

The server runs in its own container, started from the host. On Windows that means a WSL terminal, not the VS Code terminal inside the devcontainer, which has no Docker.

The server joins a private Docker network called `clef`, and its port is also published to the host. So the same server works whether you run `llm_label.py` on the host or in the devcontainer.

### Start it

In a host terminal, `cd` to the repo folder (in WSL, something like `/mnt/x/.../planning-classifier`), then run:

```
docker network create clef
docker rm -f clef-server
docker run -d --name clef-server --gpus all --network clef -p 127.0.0.1:8080:8080 -v "$(pwd)/local_llm/models:/models:ro" ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:4e6f259ed676341a95570fec504ca9d7402ae3fd265c3470afe7f7261112d0bb -m /models/Clef-Flash-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -c 4096 -np 1 -b 1024 -ub 1024
docker logs -f clef-server
```

- `network create` says the network already exists after the first time. That's fine.
- `rm -f` removes an old server, if there is one. Otherwise `docker run` fails with `name "/clef-server" is already in use`. On a first run it prints `No such container`, which is also fine.
- `$(pwd)` has to be the repo folder. In PowerShell use `${PWD}` instead.
- The image is pinned to the llama.cpp build that was tested (b12888).

Wait for the log to show `offloaded 33/33 layers to GPU` (all layers on the GPU) and then `listening on http://0.0.0.0:8080`. Then press Ctrl+C, which stops following the log but leaves the server running. If only some layers are on the GPU, something else is using GPU memory. Close it and run the commands above again.

### Connect the devcontainer

Skip this if you run `llm_label.py` on the host. VS Code gives the devcontainer a random name, and its image starts with `vsc-`:

```
docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Networks}}"
docker network connect clef <devcontainer name>
```

This only has to be done once. The connection lasts across restarts of both containers, as long as the devcontainer isn't rebuilt.

### Check

Both containers must be on `clef`:

```
docker network inspect clef --format "{{range .Containers}}{{.Name}} {{.IPv4Address}}{{println}}{{end}}"
```

This should list `clef-server` and the devcontainer. Then check from wherever `llm_label.py` will run:

```
python -c "import urllib.request, json; d = json.load(urllib.request.urlopen('http://clef-server:8080/props')); print('slots', d['total_slots'], 'n_ctx', d['default_generation_settings']['n_ctx'])"
```

This should print `slots 1 n_ctx 4096`. On the host, use `http://127.0.0.1:8080` instead of `http://clef-server:8080`, here and in the `llm_label.py` commands below. `127.0.0.1` is the default.

| What you see | Cause | Fix |
|---|---|---|
| `Temporary failure in name resolution` in the devcontainer | `clef-server` or the devcontainer isn't on `clef`. The `inspect` above lists only one of them. | `docker network connect clef clef-server`, or `docker network connect clef <devcontainer name>`, whichever is missing |
| `Connection refused`, or HTTP 503 | The server is still loading the model | Wait for `listening on` in `docker logs clef-server` |
| `slots` or `n_ctx` not `1` and `4096` | The server was started with other settings | Run the commands under "Start it" again |
| `input (N tokens) is too large to process` | A proposal plus the question is longer than one batch | Restart with larger `-b` and `-ub` |

### Why these settings

- `-b 1024 -ub 1024`: clef-flash has to read each proposal in one batch, so this allows prompts of up to 1,024 tokens, question included. The longest seen so far came to 813.
- `-c 4096 -np 1`: the context is split between slots, and more slots are no faster on one GPU. One slot keeps the whole context.

### After a reboot, and stopping

After a reboot, or once Docker Desktop has restarted, `docker start clef-server` brings the server back with the same settings and network.

Stop the server with `docker rm -f clef-server`.

## 3. Label

```
python llm_label.py --server http://clef-server:8080 --input "inputs/Planning_Applications__Official_PREMIUM_-_Scotland_2025.csv" --output outputs/clef_2025.csv
```

On the host, leave out `--server`.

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

Then delete `local_llm/`.
