"""Corpus loading, chunking, Action Plan cleaning, form-letter detection and
fitting-sample construction."""
import json
import re

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from config import IND, Settings

_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[])')


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_letters(s: Settings) -> pd.DataFrame:
    df = pd.read_csv(s.corpus_csv, dtype=str, keep_default_na=False)
    df = df.rename(columns={"subcorpus": "group"})
    df["text"] = df["text"].str.strip()
    df["n_words"] = df["text"].str.split().str.len()
    n0 = len(df)
    df = df[df["n_words"] >= s.min_letter_words].reset_index(drop=True)
    print(f"[data] loaded {n0} letters, dropped {n0 - len(df)} with < {s.min_letter_words} words")
    if s.sample:
        df = stratified_sample(df, s.sample, s.seed)
        print(f"[data] smoke-test sample: {len(df)} letters")
    df.insert(0, "letter_id", np.arange(len(df)))
    return df


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional sample with at least 5 letters per group; keeps a few exact
    duplicates of individuals' letters so that form-letter detection can be tested."""
    parts = []
    for g, d in df.groupby("group"):
        k = min(len(d), max(5, round(n * len(d) / len(df))))
        parts.append(d.sample(k, random_state=seed))
    out = pd.concat(parts)
    ind = df[df.group == IND]
    dup_texts = ind[ind.duplicated("text", keep=False)]
    if len(dup_texts):
        out = pd.concat([out, dup_texts.head(20)])
        out = out[~out.index.duplicated()]
    return out.sort_index().reset_index(drop=True)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def split_sentences(text: str) -> list:
    """The corpus holds one sentence per line (Stanza). Lines that are very
    long (several sentences glued together) are split again with a regex."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line.split()) > 60:
            out.extend(p for p in _SENT_SPLIT.split(line) if p.strip())
        else:
            out.append(line)
    return out


def chunk_text(text: str, max_words: int, min_words: int) -> list:
    """Greedily pack whole sentences into chunks of <= max_words words.
    Sentences longer than max_words are cut; a final chunk shorter than
    min_words is merged into the previous one."""
    chunks, cur, n = [], [], 0
    for sent in split_sentences(text):
        words = sent.split()
        pieces = [words[i:i + max_words] for i in range(0, len(words), max_words)]
        for p in pieces:
            if cur and n + len(p) > max_words:
                chunks.append(cur)
                cur, n = [], 0
            cur.extend(p)
            n += len(p)
    if cur:
        if chunks and n < min_words:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return [" ".join(c) for c in chunks]


def normalize_quotes(t: str) -> str:
    return t.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")


def clean_plan(raw: str) -> str:
    """Turn the line-wrapped PDF text of the AI Action Plan into one sentence per line:
    join wrapped lines, keep hyphenated compounds, drop page numbers, footnote
    markers and the repeated 'Recommended Policy Actions' heading."""
    parts = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"\d{1,3}", line) or line == "Recommended Policy Actions":
            continue
        if line.startswith("•"):
            line = "\n" + line.lstrip("•").strip()
        parts.append(line)
    text = ""
    for line in parts:
        if text.endswith("-") and line[:1].islower():
            text += line
        else:
            text += " " + line
    text = normalize_quotes(text)
    # footnote markers: a 1-2 digit number right after sentence-final punctuation
    text = re.sub(r'(?<=[.,;:"\')\]])\s*\d{1,2}(?=\s|$)', "", text)
    sents = []
    for block in text.split("\n"):
        sents.extend(p.strip() for p in _SENT_SPLIT.split(block.strip()) if p.strip())
    return "\n".join(sents)


def build_chunks(letters: pd.DataFrame, plan_text: str, s: Settings) -> pd.DataFrame:
    rows = []
    for lid, g, text in zip(letters.letter_id, letters.group, letters.text):
        for i, c in enumerate(chunk_text(text, s.chunk_words, s.min_chunk_words)):
            rows.append((lid, g, "corpus", i, c))
    for i, c in enumerate(chunk_text(plan_text, s.chunk_words, s.min_chunk_words)):
        rows.append((-1, "action_plan", "plan", i, c))
    ch = pd.DataFrame(rows, columns=["letter_id", "group", "source", "chunk_no", "text"])
    ch.insert(0, "chunk_id", np.arange(len(ch)))
    ch["n_words"] = ch.text.str.split().str.len()
    return ch


# --------------------------------------------------------------------------
# Form letters
# --------------------------------------------------------------------------
def _shingles(text: str, k: int = 3, max_words: int = 1500) -> set:
    w = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()[:max_words]
    if len(w) < k:
        return {" ".join(w)}
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def detect_form_letters(letters: pd.DataFrame, letter_emb: np.ndarray, s: Settings) -> pd.DataFrame:
    """Group letters into campaigns (exact or near-duplicate texts).

    exact: identical text after lower-casing and stripping punctuation
    near:  cosine(letter embeddings) >= near_dup_emb AND word-3-gram Jaccard >= near_dup_jaccard
    Campaigns are the connected components of the resulting graph."""
    n = len(letters)
    norm = letters.text.map(lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()).values
    src, dst = [], []

    # exact duplicates
    first = {}
    n_exact = 0
    for i, t in enumerate(norm):
        if t in first:
            src.append(first[t]); dst.append(i); n_exact += 1
        else:
            first[t] = i

    # near duplicates
    nn = NearestNeighbors(radius=1 - s.near_dup_emb, metric="cosine", algorithm="brute", n_jobs=s.n_jobs)
    nn.fit(letter_emb)
    neigh = nn.radius_neighbors(letter_emb, return_distance=False)
    sh_cache = {}

    def sh(i):
        if i not in sh_cache:
            sh_cache[i] = _shingles(letters.text.iat[i])
        return sh_cache[i]

    n_near = 0
    for i, js in enumerate(neigh):
        for j in js:
            if j <= i or norm[i] == norm[j]:
                continue
            a, b = sh(i), sh(j)
            if len(a & b) / max(1, len(a | b)) >= s.near_dup_jaccard:
                src.append(i); dst.append(j); n_near += 1

    g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    sizes = np.bincount(comp)
    out = letters.copy()
    out["campaign_size"] = sizes[comp]
    out["campaign_id"] = np.where(out.campaign_size > 1, comp, -1)
    # keep the first letter of each campaign (and all singletons)
    out["dedup_keep"] = ~pd.Series(comp).duplicated().values
    out["exact_dup"] = pd.Series(norm).duplicated(keep=False).values
    camp = out[out.campaign_size > 1]
    print(f"[data] form letters: {camp.campaign_id.nunique()} campaigns covering {len(camp)} letters "
          f"(exact edges {n_exact}, near-duplicate edges {n_near}); largest campaign {sizes.max()}")
    return out


# --------------------------------------------------------------------------
# Fitting / application sets
# --------------------------------------------------------------------------
def fit_mask(model: str, letters: pd.DataFrame, chunks: pd.DataFrame, s: Settings) -> np.ndarray:
    """Chunks used to *discover* topics.

    joint: one letter per form-letter campaign, each group capped at group_cap
           chunks (sampled by whole letters) -> balanced discovery
    ind / rest: one letter per campaign, no cap."""
    L = letters[letters.dedup_keep]
    if model == "ind":
        L = L[L.group == IND]
    elif model == "rest":
        L = L[L.group != IND]
    rng = np.random.default_rng(s.seed)
    keep = []
    for g, d in L.groupby("group"):
        if model == "joint" and s.group_cap and d.n_chunks.sum() > s.group_cap:
            total = 0
            for i in rng.permutation(len(d)):
                if total >= s.group_cap:
                    break
                keep.append(d.letter_id.iat[i])
                total += d.n_chunks.iat[i]
        else:
            keep.extend(d.letter_id.tolist())
    return ((chunks.source == "corpus") & chunks.letter_id.isin(set(keep))).values


def apply_mask(model: str, chunks: pd.DataFrame) -> np.ndarray:
    """Chunks the fitted model is applied to (all of the model's letters + the plan)."""
    if model == "ind":
        m = (chunks.group == IND)
    elif model == "rest":
        m = (chunks.source == "corpus") & (chunks.group != IND)
    else:
        m = chunks.source == "corpus"
    return (m | (chunks.source == "plan")).values


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
def load_cache(s: Settings):
    meta_p = s.cache_dir / "meta.json"
    if not meta_p.exists():
        raise SystemExit("No cache found - run the 'embed' step first.")
    meta = json.loads(meta_p.read_text())
    if meta["key"] != s.cache_key():
        raise SystemExit("Cache was built with different settings - re-run the 'embed' step "
                         "(or use a different --out directory).")
    letters = pd.read_parquet(s.cache_dir / "letters.parquet")
    chunks = pd.read_parquet(s.cache_dir / "chunks.parquet")
    emb = np.load(s.cache_dir / "emb.npy")
    return letters, chunks, emb
