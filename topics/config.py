"""Central configuration for the topic-modelling pipeline.

Everything that is a methodological choice lives here, so that it can be
reported in the paper and changed in one place. Command-line flags of
pipeline.py override some of these values (see Settings.from_args).
"""
import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(os.environ.get("LEIBHAM_ROOT", Path(__file__).resolve().parents[2]))

# --------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------
IND = "individuals"
GROUP_NAMES = {
    "academia": "Academia",
    "individuals": "Individuals",
    "industry-professional-scientificassoc": "Ind./Prof./Sci. assoc.",
    "non-federal": "Non-federal",
    "non-profit": "Non-profit",
    "private-sector": "Private sector",
    "REST": "REST (pooled)",
    "action_plan": "AI Action Plan",
}
# Groups with fewer letters than this are reported descriptively only
# (left out of significance tests). With the current corpus: non-federal (10).
MIN_LETTERS_FOR_TESTS = 20

# --------------------------------------------------------------------------
# Hyper-parameter grid for the automatic evaluation (evaluate.py)
# --------------------------------------------------------------------------
GRID_N_NEIGHBORS = [15, 50]
GRID_MIN_CLUSTER_SIZE = [30, 60, 120, 240]
GRID_SEEDS = [0, 1, 2]
# --quick (smoke tests / fast runs)
QUICK_N_NEIGHBORS = [15]
QUICK_MIN_CLUSTER_SIZE = [15, 30]
QUICK_SEEDS = [0, 1]

UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0
HDBSCAN_MIN_SAMPLES = 10          # fixed; min_cluster_size is searched

# Selection rule, fixed before looking at results:
#   among configurations with outlier share <= MAX_OUTLIERS and
#   MIN_K <= number of topics <= MAX_K, pick the one with the highest mean
#   NPMI over seeds; break ties with topic diversity.
SELECT_MAX_OUTLIERS = 0.40
SELECT_MIN_K = 10
SELECT_MAX_K = 60

# Manual override of the automatically selected configuration, per model.
# Example: OVERRIDES["joint"] = {"n_neighbors": 15, "min_cluster_size": 60, "seed": 0}
OVERRIDES = {"joint": None, "ind": None, "rest": None}

# --------------------------------------------------------------------------
# Topic representation / analysis
# --------------------------------------------------------------------------
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"   # words only, no numbers
TOP_N_WORDS = 10                  # words per topic shown/used for coherence
DIVERSITY_TOP_N = 25              # words per topic used for topic diversity
OUTLIER_SIM_PERCENTILE = 25       # outlier chunk -> nearest topic only if its cosine similarity
                                  # is >= this percentile of members' similarity to their own topic
N_THEMES = 10                     # themes = cut of the topic hierarchy
N_BOOT = 1000                     # bootstrap resamples (letters / plan chunks)
N_PERM = 2000                     # permutations for group-difference tests
MATCH_SIM_THRESHOLD = 0.7         # joint <-> split topic match counts as "same topic"


@dataclass
class Settings:
    corpus_csv: Path = ROOT / "data" / "AI_corpus.csv"
    plan_txt: Path = ROOT / "data" / "Winning the Race AMERICA.txt"
    out_dir: Path = Path(os.environ.get("TOPICS_OUT", ROOT / "code" / "topics" / "output"))

    embed_model: str = "sentence-transformers/all-mpnet-base-v2"
    max_seq_len: int = 384
    embed_batch: int = 64

    chunk_words: int = 120         # max words per chunk
    min_chunk_words: int = 25      # shorter tails are merged into the previous chunk
    min_letter_words: int = 5      # letters shorter than this are dropped (empty / boilerplate)

    group_cap: int = 4000          # max chunks per group in the joint model's fitting sample
    near_dup_emb: float = 0.95     # candidate form letters: cosine of letter embeddings >= this
    near_dup_jaccard: float = 0.6  # ...confirmed if word-3-gram Jaccard >= this

    sample: int = 0                # >0: stratified sample of N letters (smoke test)
    quick: bool = False
    lda_baseline: bool = True
    seed: int = 0                  # seed for sampling / bootstrap
    n_jobs: int = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    @property
    def cache_dir(self) -> Path:
        return self.out_dir / "cache"

    @property
    def results_dir(self) -> Path:
        return self.out_dir / "results"

    @property
    def models_dir(self) -> Path:
        return self.out_dir / "models"

    def grid(self):
        if self.quick:
            return QUICK_N_NEIGHBORS, QUICK_MIN_CLUSTER_SIZE, QUICK_SEEDS
        return GRID_N_NEIGHBORS, GRID_MIN_CLUSTER_SIZE, GRID_SEEDS

    def cache_key(self) -> dict:
        """Everything the cached chunks/embeddings depend on."""
        return {
            "corpus_csv": str(self.corpus_csv), "plan_txt": str(self.plan_txt),
            "embed_model": self.embed_model, "max_seq_len": self.max_seq_len,
            "chunk_words": self.chunk_words, "min_chunk_words": self.min_chunk_words,
            "min_letter_words": self.min_letter_words, "sample": self.sample, "seed": self.seed,
            "near_dup_emb": self.near_dup_emb, "near_dup_jaccard": self.near_dup_jaccard,
        }

    def make_dirs(self):
        for d in (self.cache_dir, self.results_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_args(cls, args) -> "Settings":
        s = cls()
        upd = {}
        for name in ("out_dir", "embed_model", "chunk_words", "group_cap", "sample", "quick", "corpus_csv", "plan_txt"):
            val = getattr(args, name, None)
            if val is None or (isinstance(val, bool) and not val):
                continue
            upd[name] = Path(val) if name in ("out_dir", "corpus_csv", "plan_txt") else val
        if getattr(args, "no_lda", False):
            upd["lda_baseline"] = False
        return replace(s, **upd)


def group_name(g: str) -> str:
    return GROUP_NAMES.get(g, g)
