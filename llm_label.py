"""Label is_housebuilding from proposal text with clef-flash on a llama.cpp server

Start the server first, see clef_labelling.md.
"""

import argparse
import hashlib
import json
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

# open weights (Apache 2.0), answers typed questions with a probability
# part of the cache key, so keep it as it is
MODEL = "cloudflare/clef-flash"

DEFAULT_SERVER = "http://127.0.0.1:8080"

# llama.cpp server endpoint for decision models
SERVER_PATH = "/v1/systemone"

# 1 in DEV_FOLDS of the texts are dev, change the question using dev rows only
DEV_FOLDS = 5

MAX_ATTEMPTS = 6

# the labelling conventions of planning.xlsx and the Scotland labels
# chosen on dev rows, a short question separated the classes better than long lists
# changing it changes the cache key, so every text is asked again
QUESTION = {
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
            "caravans, section 75 obligations, garages, and non-residential development."
        ),
    },
}


class FatalError(Exception):
    """An error that retrying or moving to the next row will not fix"""


def normalise(text):
    """Same lower case text as training, with whitespace runs collapsed"""
    return " ".join(str(text).lower().split())


def is_dev(text):
    """Stable dev / test split on the text, so duplicates always share a split"""
    digest = hashlib.sha256(normalise(text).encode()).hexdigest()
    return int(digest, 16) % DEV_FOLDS == 0


def cache_key(model, host, text):
    """Changes with the model file, question or text, so stale answers are never reused"""
    content = json.dumps([model, host, QUESTION, normalise(text)], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


class Cache:
    """Answers appended to a jsonl file, so an interrupted run resumes where it stopped"""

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


def request_body(text):
    return {
        "state": {"proposal": str(text).strip()},
        "questions": {"is_housebuilding": QUESTION},
    }


def server_model_file(server):
    """The model file the server has loaded, the file name only so the cache key is
    the same on any machine"""
    try:
        with urllib.request.urlopen(f"{server}/v1/models", timeout=10) as response:
            model_id = json.load(response)["data"][0]["id"]
    except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as err:
        sys.exit(
            f"No llama.cpp server at {server} ({err}). Start it first, "
            "see clef_labelling.md, or give its url with --server"
        )
    return model_id.replace("\\", "/").rsplit("/", 1)[-1]


def ask(server, text):
    """Return the probability of yes (None if refused) for one proposal"""
    data = json.dumps(request_body(text)).encode()
    headers = {"Content-Type": "application/json"}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(
            server + SERVER_PATH, data=data, headers=headers
        )
        try:
            # the server answers one request at a time, others wait in its queue
            with urllib.request.urlopen(request, timeout=600) as response:
                payload = json.load(response)
            answer = payload["answers"]["is_housebuilding"]
            if answer["type"] == "refusal":
                return None
            return float(answer["noul"])
        except urllib.error.HTTPError as err:
            body = err.read().decode(errors="replace")
            problem = f"HTTP {err.code}: {body[:300]}"
            if err.code not in (408, 429) and err.code < 500:
                raise FatalError(problem) from err
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as err:
            problem = f"{type(err).__name__}: {err}"
        except (KeyError, TypeError, ValueError) as err:
            raise FatalError(f"Unexpected response: {str(payload)[:300]}") from err

        if attempt < MAX_ATTEMPTS:
            time.sleep(min(30, 2 ** (attempt - 1)) + random.random())
    raise FatalError(f"Gave up after {MAX_ATTEMPTS} attempts. {problem}")


def label_texts(texts, server, host, cache, workers):
    """Ask about every text not already cached, returns the number of requests"""
    todo = [t for t in texts if cache_key(MODEL, host, t) not in cache.answers]
    print(f"Already cached: {len(texts) - len(todo)}, to request: {len(todo)}")
    start = time.monotonic()

    stop = threading.Event()

    def label_one(text):
        if stop.is_set():
            return
        prob = ask(server, text)
        cache.add(
            {
                "key": cache_key(MODEL, host, text),
                "model": MODEL,
                "host": host,
                "text": normalise(text),
                "prob": prob,
            }
        )

    done = 0
    last_print = start
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label_one, t) for t in todo]
        try:
            for future in as_completed(futures):
                future.result()
                done += 1
                now = time.monotonic()
                # every 100 texts, or every minute on a slow CPU
                if done % 100 == 0 or now - last_print >= 60 or done == len(todo):
                    last_print = now
                    elapsed = now - start
                    left = elapsed / done * (len(todo) - done)
                    print(
                        f"  {done} of {len(todo)}, {elapsed / done:.2f}s per text, "
                        f"about {left / 60:.0f} min left",
                        flush=True,
                    )
        except (FatalError, KeyboardInterrupt):
            stop.set()
            pool.shutdown(cancel_futures=True)
            raise
    return done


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
        "--server",
        default=DEFAULT_SERVER,
        help="url of the llama.cpp server running clef-flash (default: %(default)s)",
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
        default=1,
        help="requests at the same time, more is no faster on one GPU "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/llm_cache.jsonl"),
        help="answers so far (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the row counts and an example request, then stop",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    df = load_rows(args)
    texts = df["text"].tolist()

    if args.dry_run:
        if texts:
            print("Example request:")
            print(json.dumps(request_body(texts[0]), indent=2))
        return

    server = args.server.rstrip("/")
    # the loaded file names the quantisation, so each file has its own cache entries
    host = f"local:{server_model_file(server)}"
    print(f"Server {server}, model {host}")

    cache = Cache(args.cache)
    try:
        n_requests = label_texts(texts, server, host, cache, args.workers)
    except FatalError as err:
        sys.exit(
            f"{err}\nStopped. Answers so far are in {args.cache}, rerun to resume."
        )
    print(f"Requests: {n_requests}")

    df["llm_prob"] = [cache.answers[cache_key(MODEL, host, t)]["prob"] for t in texts]
    refused = df["llm_prob"].isna()
    if refused.any():
        print(f"Refused, left out of the output: {refused.sum()}")
        df = df[~refused]
    df["llm_label"] = (df["llm_prob"] >= args.threshold).astype(int)
    df["model"] = MODEL
    df["host"] = host

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="text_key").to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
