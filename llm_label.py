"""Label is_housebuilding from proposal text using a decision model on OpenRouter

Reads OPENROUTER_API_KEY from the environment or a .env file beside this script.
With --local, asks a llama.cpp server instead (runs faster if a local GPU). 
LLAMA_API_KEY is sent if set, for a server started with --api-key.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import filter_in_scope, load_training

API_URL = "https://openrouter.ai/api/alpha/decisions"

# open weights (Apache 2.0), answers typed questions with a probability
DEFAULT_MODEL = "cloudflare/clef-flash"

# one host only, the same model gives slightly different answers on different hosts
DEFAULT_HOST = "cloudflare"

# for the --dry-run cost estimate only, clef-flash hosted by Cloudflare
PRICE_PER_M_INPUT_TOKENS = 0.038

# rough size of one request, for the --dry-run cost estimate only
CHARS_PER_TOKEN = 4

# 1 in DEV_FOLDS of the texts are dev, change the question using dev rows only
DEV_FOLDS = 5

MAX_ATTEMPTS = 6

# llama.cpp server endpoint for decision models, same question and answer format
LOCAL_PATH = "/v1/systemone"

# the labelling conventions of planning.xlsx and the Scotland labels
# chosen on dev rows, a short question separated the classes better than long lists
QUESTION = {
    "type": "noul",
    "instructions": (
        "Does `proposal`, a Scottish planning application description, say that one or "
        "more permanent homes (house, dwelling, flat, residential development) will be "
        "created, rebuilt, or were approved but are not yet built?"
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
            "caravans, section 75 obligations, garages, and non-residential development."
        ),
    },
}


class FatalError(Exception):
    """An error that retrying or moving to the next row will not fix"""


def load_env(path):
    """Set KEY=value lines of a .env file as environment variables, if not already set"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().removeprefix("export ")
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def normalise(text):
    """Same lower case text as training, with whitespace runs collapsed"""
    return " ".join(str(text).lower().split())


def is_dev(text):
    """Stable dev / test split on the text, so duplicates always share a split"""
    digest = hashlib.sha256(normalise(text).encode()).hexdigest()
    return int(digest, 16) % DEV_FOLDS == 0


def cache_key(model, host, text):
    """Changes with the model, host, question or text, so stale answers are never reused"""
    content = json.dumps([model, host, QUESTION, normalise(text)], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


class Cache:
    """Answers appended to a jsonl file, so an interrupted run resumes without paying twice"""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.answers = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.answers[row["key"]] = row
                    except (json.JSONDecodeError, KeyError):
                        continue  # line cut short by an interrupted run

    def add(self, row):
        with self.lock:
            self.answers[row["key"]] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


def request_body(model, host, text, local=False):
    body = {
        "state": {"proposal": str(text).strip()},
        "questions": {"is_housebuilding": QUESTION},
    }
    if not local:
        body = {
            "model": model,
            "provider": {"only": [host], "allow_fallbacks": False},
            **body,
        }
    return body


def auth_headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def local_model_name(server, api_key=None):
    """The model file a llama.cpp server has loaded, used as the host in the cache key

    The file name only, so the same file gives the same cache key on any machine
    """
    request = urllib.request.Request(
        f"{server}/v1/models", headers=auth_headers(api_key)
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            model_id = json.load(response)["data"][0]["id"]
    except urllib.error.HTTPError as err:
        sys.exit(
            f"llama.cpp server at {server} said HTTP {err.code}, check LLAMA_API_KEY"
        )
    except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as err:
        sys.exit(f"No llama.cpp server at {server} ({err}), start it first")
    return model_id.replace("\\", "/").rsplit("/", 1)[-1]


def is_transient(status, body):
    """Whether an http error is worth retrying"""
    # a 402 is out of credit, unless it is the limit on spend by running requests
    in_flight = status == 402 and "openrouter_in_flight_budget" in body
    return status in (408, 429) or status >= 500 or in_flight


def ask(api_key, model, host, text, server=None):
    """Return the probability of yes (None if refused) and the response for one proposal

    server is a llama.cpp server url, None for OpenRouter. api_key is the key of
    whichever is used, optional for a llama.cpp server
    """
    data = json.dumps(request_body(model, host, text, local=bool(server))).encode()
    url = server + LOCAL_PATH if server else API_URL
    headers = auth_headers(api_key)
    # a local server on cpu answers one request at a time, others wait in its queue
    timeout = 600 if server else 60
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=data, headers=headers)
        wait = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            answer = payload["answers"]["is_housebuilding"]
            if answer["type"] == "refusal":
                return None, payload
            return float(answer["noul"]), payload
        except urllib.error.HTTPError as err:
            body = err.read().decode(errors="replace")
            problem = f"HTTP {err.code}: {body[:300]}"
            if not is_transient(err.code, body):
                raise FatalError(problem) from err
            retry_after = err.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else None
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as err:
            problem = f"{type(err).__name__}: {err}"
        except (KeyError, TypeError, ValueError) as err:
            raise FatalError(f"Unexpected response: {str(payload)[:300]}") from err

        if attempt < MAX_ATTEMPTS:
            time.sleep(wait or min(30, 2 ** (attempt - 1)) + random.random())
    raise FatalError(f"Gave up after {MAX_ATTEMPTS} attempts. {problem}")


def label_texts(texts, api_key, model, host, cache, workers, server=None):
    """Ask about every text not already cached, returns the cost and number of requests"""
    todo = [t for t in texts if cache_key(model, host, t) not in cache.answers]
    print(f"Already cached: {len(texts) - len(todo)}, to request: {len(todo)}")
    every = 10 if server else 100
    start = time.monotonic()

    stop = threading.Event()

    def label_one(text):
        if stop.is_set():
            return None
        prob, payload = ask(api_key, model, host, text, server)
        usage = payload.get("usage") or {}
        cache.add(
            {
                "key": cache_key(model, host, text),
                "model": model if server else payload.get("model") or model,
                "host": host if server else payload.get("provider") or host,
                "text": normalise(text),
                "prob": prob,
                "cost": usage.get("cost"),
                "input_tokens": usage.get("input_tokens"),
            }
        )
        return usage

    cost, done = 0.0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label_one, t) for t in todo]
        try:
            for future in as_completed(futures):
                usage = future.result()
                done += 1
                cost += usage.get("cost") or 0 if usage else 0
                if done % every == 0 or done == len(todo):
                    elapsed = time.monotonic() - start
                    left = elapsed / done * (len(todo) - done)
                    print(
                        f"  {done} of {len(todo)}, ${cost:.4f}, "
                        f"{elapsed / done:.2f}s per text, "
                        f"about {left / 60:.0f} min left",
                        flush=True,
                    )
        except (FatalError, KeyboardInterrupt):
            stop.set()
            pool.shutdown(cancel_futures=True)
            raise
    return cost, done


def estimate_cost(texts, model, host):
    chars = sum(
        len(json.dumps(request_body(model, host, t, local=True))) for t in texts
    )
    return chars / CHARS_PER_TOKEN / 1e6 * PRICE_PER_M_INPUT_TOKENS


def load_rows(args):
    """Rows to label as id and text, one row per distinct text"""
    if args.input.suffix == ".xlsx":
        # the training spreadsheet has no id col, the row position identifies a row
        df = load_training(args.input)
        df = pd.DataFrame({"id": df.index, "text": df["proposal_text"]})
    else:
        df = pd.read_csv(args.input, low_memory=False)
        missing = [c for c in (args.id_col, args.text_col) if c not in df.columns]
        if missing:
            sys.exit(f"Columns not in {args.input}: {', '.join(missing)}")
        if not args.no_filter:
            try:
                df = filter_in_scope(df)
            except ValueError as err:
                sys.exit(str(err))
        df = pd.DataFrame({"id": df[args.id_col], "text": df[args.text_col]})

    df = df[df["text"].fillna("").str.strip() != ""]
    df["text_key"] = df["text"].map(normalise)
    n_rows = len(df)
    df = df.drop_duplicates("text_key")
    print(f"Rows: {n_rows}, distinct texts: {len(df)}")

    if args.exclude_train:
        train = set(load_training(args.exclude_train)["proposal_text"].map(normalise))
        df = df[~df["text_key"].isin(train)]
        print(f"Not in {args.exclude_train}: {len(df)}")

    if args.split != "all":
        df = df[df["text"].map(is_dev) == (args.split == "dev")]
        print(f"In the {args.split} split: {len(df)}")

    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=args.seed)
        print(f"Sampled: {len(df)}")
    return df


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="applications csv, or the labelling spreadsheet (xlsx)",
    )
    parser.add_argument("--output", required=True, type=Path, help="labels csv")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="OpenRouter decisions model (default: %(default)s)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="OpenRouter provider slug, the only host used (default: %(default)s)",
    )
    parser.add_argument(
        "--local",
        nargs="?",
        const="http://127.0.0.1:8080",
        metavar="URL",
        help="use a llama.cpp server running clef-flash instead of OpenRouter, give "
        "the url of a server on another machine, "
        "--model and --host are ignored (default url: %(const)s)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="probability at or above which a row is housebuilding (default: %(default)s)",
    )
    parser.add_argument(
        "--sample", type=int, help="label a random sample of this many texts"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="sample seed (default: %(default)s)"
    )
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test"],
        default="all",
        help="dev is for adjusting the question, test is for the reported scores "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--exclude-train",
        type=Path,
        help="training spreadsheet, texts in it are left out",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="skip the application / development type filter, csv input only",
    )
    parser.add_argument("--id-col", default="keyval", help="default: %(default)s")
    parser.add_argument("--text-col", default="proposal", help="default: %(default)s")
    parser.add_argument(
        "--workers",
        type=int,
        help="requests at the same time (default: 8, or 1 with --local)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/llm_cache.jsonl"),
        help="answers already paid for (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the row counts, estimated cost and an example request, then stop",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    load_env(Path(__file__).parent / ".env")

    df = load_rows(args)
    texts = df["text"].tolist()

    server = args.local.rstrip("/") if args.local else None
    if server:
        # the loaded file names the quantisation, so each file has its own cache entries
        args.model = DEFAULT_MODEL
        args.host = f"local:{local_model_name(server, os.environ.get('LLAMA_API_KEY'))}"
        print(f"Local server {server}, model {args.host}")
    workers = args.workers or (1 if server else 8)

    if args.dry_run and server:
        print(f"Example request to {server}{LOCAL_PATH}:")
        print(json.dumps(request_body(args.model, args.host, texts[0], True), indent=2))
        return
    if args.dry_run:
        estimate = estimate_cost(texts, args.model, args.host)
        print(
            f"\nRough cost at clef-flash pricing, ignoring the cache: ${estimate:.2f}"
        )
        if texts:
            print("Example request:")
            print(json.dumps(request_body(args.model, args.host, texts[0]), indent=2))
        return

    api_key = os.environ.get("LLAMA_API_KEY" if server else "OPENROUTER_API_KEY")
    if not api_key and not server:
        sys.exit("OPENROUTER_API_KEY not set, add OPENROUTER_API_KEY=... to .env")

    cache = Cache(args.cache)
    try:
        cost, n_requests = label_texts(
            texts, api_key, args.model, args.host, cache, workers, server
        )
    except FatalError as err:
        sys.exit(
            f"{err}\nStopped. Answers so far are in {args.cache}, rerun to resume."
        )
    print(f"Requests: {n_requests}, cost reported by OpenRouter: ${cost:.4f}")

    df["llm_prob"] = [
        cache.answers[cache_key(args.model, args.host, t)]["prob"] for t in texts
    ]
    refused = df["llm_prob"].isna()
    if refused.any():
        print(f"Refused, left out of the output: {refused.sum()}")
        df = df[~refused]
    df["llm_label"] = (df["llm_prob"] >= args.threshold).astype(int)
    df["model"] = args.model
    df["host"] = args.host

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="text_key").to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
