"""Shared topic-model helpers: vectorizer, UMAP/HDBSCAN factories, and the
automatic evaluation metrics (coherence, diversity)."""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import config
from config import Settings


def make_vectorizer(**kw) -> CountVectorizer:
    return CountVectorizer(stop_words="english", token_pattern=config.TOKEN_PATTERN, **kw)


def tokenize(docs):
    analyzer = make_vectorizer().build_analyzer()
    return [analyzer(d) for d in docs]


def make_umap(n_neighbors: int, seed: int):
    from umap import UMAP
    return UMAP(n_neighbors=n_neighbors, n_components=config.UMAP_N_COMPONENTS,
                min_dist=config.UMAP_MIN_DIST, metric="cosine", random_state=seed)


def make_hdbscan(min_cluster_size: int, s: Settings):
    from hdbscan import HDBSCAN
    return HDBSCAN(min_cluster_size=min_cluster_size,
                   min_samples=min(config.HDBSCAN_MIN_SAMPLES, min_cluster_size),
                   metric="euclidean", cluster_selection_method="eom",
                   prediction_data=True, core_dist_n_jobs=s.n_jobs)


def umap_projection(s: Settings, model: str, E: np.ndarray, n_neighbors: int, seed: int) -> np.ndarray:
    """UMAP projection of the fitting sample, cached on disk (deterministic given the seed)."""
    p = s.cache_dir / f"umap_{model}_cap{s.group_cap}_n{len(E)}_nn{n_neighbors}_s{seed}.npy"
    if p.exists():
        return np.load(p)
    print(f"[umap] fitting {model} nn={n_neighbors} seed={seed} on {len(E)} chunks")
    R = make_umap(n_neighbors, seed).fit_transform(E).astype(np.float32)
    np.save(p, R)
    return R


class FixedUMAP:
    """Wraps a fitted UMAP so that BERTopic re-uses exactly the projection of the
    training data (identical to the evaluation grid) and calls .transform only
    for new documents."""

    def __init__(self, umap_model, train_embeddings):
        self.umap = umap_model
        self.train = train_embeddings

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if X.shape == self.train.shape and np.array_equal(X, self.train):
            return self.umap.embedding_
        return self.umap.transform(X)


def topic_words(topic_model, topn: int, aspect: str = None) -> dict:
    """{topic: [words]} for all non-outlier topics (Main c-TF-IDF or an aspect)."""
    out = {}
    if aspect:
        src = topic_model.topic_aspects_.get(aspect, {})
        items = src.items()
    else:
        items = topic_model.get_topics().items()
    for t, words in items:
        if t == -1 or not words:
            continue
        out[t] = [w for w, _ in words if w][:topn]
    return out


def coherence(words: dict, tokens, dictionary, measure: str, processes: int) -> float:
    from gensim.models.coherencemodel import CoherenceModel
    topics = [[w for w in ws[:config.TOP_N_WORDS] if w in dictionary.token2id] for ws in words.values()]
    topics = [t for t in topics if len(t) >= 2]
    if len(topics) < 2:
        return float("nan")
    cm = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary, coherence=measure,
                        topn=config.TOP_N_WORDS, processes=max(1, processes))
    return float(cm.get_coherence())


def diversity(words: dict, topn: int = config.DIVERSITY_TOP_N) -> float:
    lists = [ws[:topn] for ws in words.values() if ws]
    if not lists:
        return float("nan")
    allw = [w for ws in lists for w in ws]
    return len(set(allw)) / len(allw)


def evaluate_words(words: dict, tokens, dictionary, s: Settings) -> dict:
    return {
        "npmi": coherence(words, tokens, dictionary, "c_npmi", s.n_jobs),
        "c_v": coherence(words, tokens, dictionary, "c_v", s.n_jobs),
        "diversity": diversity(words),
    }
