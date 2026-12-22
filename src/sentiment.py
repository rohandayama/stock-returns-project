"""Headline sentiment with FinBERT (ProsusAI/finbert).

Score = P(positive) - P(negative), in [-1, 1]. Scores are cached by headline
text in data/processed/sentiment_cache.parquet, so each unique headline is only
ever run through the model once. The cache is saved every few thousand
headlines, so an interrupted run picks up where it left off.
"""

import hashlib
import os
import time

import pandas as pd

from src import config

# Keep the downloaded model inside the project (git-ignored) rather than ~/.cache.
os.environ.setdefault("HF_HOME", str(config.ROOT / ".cache" / "huggingface"))

import torch  # noqa: E402  (must come after HF_HOME is set)
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

MODEL_NAME = "ProsusAI/finbert"
CACHE_FILE = config.PROCESSED_DIR / "sentiment_cache.parquet"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_cache() -> pd.DataFrame:
    if CACHE_FILE.exists():
        return pd.read_parquet(CACHE_FILE)
    return pd.DataFrame(columns=["key", "p_pos", "p_neg", "p_neu"])


@torch.no_grad()
def _score_texts(texts: list[str], cache: pd.DataFrame, batch_size: int = 128,
                 save_every: int = 20_000) -> pd.DataFrame:
    """Run FinBERT on `texts` and append the probabilities to `cache`."""
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()
    # Look up label positions from the model config instead of hard-coding them.
    idx = {label.lower(): i for i, label in model.config.id2label.items()}

    # Sorting by length keeps padding (and wasted compute) to a minimum.
    texts = sorted(texts, key=len)
    rows, done, t0 = [], 0, time.time()
    print(f"FinBERT: scoring {len(texts):,} new headlines on {device}")

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=64,
                        return_tensors="pt").to(device)
        probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
        rows.extend(zip(map(_key, batch), probs[:, idx["positive"]],
                        probs[:, idx["negative"]], probs[:, idx["neutral"]]))
        done += len(batch)

        if len(rows) >= save_every or done == len(texts):
            new = pd.DataFrame(rows, columns=["key", "p_pos", "p_neg", "p_neu"])
            cache = pd.concat([cache, new], ignore_index=True) if len(cache) else new
            cache.to_parquet(CACHE_FILE, index=False)
            rows = []
            rate = done / (time.time() - t0)
            print(f"  {done:,}/{len(texts):,} ({rate:,.0f}/s, "
                  f"~{(len(texts) - done) / rate / 60:.1f} min left)")
    return cache


def score_headlines(headlines: pd.DataFrame) -> pd.DataFrame:
    """Add p_pos, p_neg, p_neu and sentiment (= p_pos - p_neg) columns."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    keys = headlines["headline"].map(_key)
    cache = _load_cache()

    have = set(cache["key"])
    todo = headlines.loc[~keys.isin(have), "headline"].drop_duplicates().tolist()
    print(f"FinBERT: {keys.nunique() - len(set(map(_key, todo))):,} unique headlines "
          f"cached, {len(todo):,} to score")
    if todo:
        cache = _score_texts(todo, cache)

    probs = cache.drop_duplicates("key").set_index("key")
    out = (headlines.assign(key=keys.values)
           .merge(probs, left_on="key", right_index=True, how="left")
           .drop(columns="key"))
    out["sentiment"] = out["p_pos"] - out["p_neg"]
    return out
