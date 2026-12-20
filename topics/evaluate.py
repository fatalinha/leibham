"""Step 2: automatic evaluation over a hyper-parameter grid, and selection of
the final configuration with a rule fixed in advance (see config.py)."""
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import config
import data
import tm
from config import Settings


def _fit_bertopic(docs, R, mcs, s):
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=tm.make_hdbscan(mcs, s),
                     vectorizer_model=tm.make_vectorizer(), top_n_words=config.DIVERSITY_TOP_N,
                     calculate_probabilities=False, verbose=False)
    model.fit(docs, embeddings=R)
    return model


def lda_baseline(docs, tokens, dictionary, k, s):
    from sklearn.decomposition import LatentDirichletAllocation
    vec = tm.make_vectorizer(min_df=5 if len(docs) > 2000 else 2, max_df=0.5)
    X = vec.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=30,
                                    random_state=0, n_jobs=s.n_jobs)
    lda.fit(X)
    vocab = np.array(vec.get_feature_names_out())
    words = {t: vocab[np.argsort(-row)[:config.DIVERSITY_TOP_N]].tolist() for t, row in enumerate(lda.components_)}
    return {"model": "LDA", "k": k, **tm.evaluate_words(words, tokens, dictionary, s)}


def select(agg: pd.DataFrame) -> pd.Series:
    ok = agg[(agg.outliers <= config.SELECT_MAX_OUTLIERS) &
             (agg.n_topics >= config.SELECT_MIN_K) & (agg.n_topics <= config.SELECT_MAX_K)]
    if ok.empty:
        print("[evaluate] WARNING: no configuration satisfies the outlier/K constraints - "
              "selecting the best NPMI overall; consider adjusting the grid")
        ok = agg
    return ok.sort_values(["npmi", "diversity"], ascending=False).iloc[0]


def run(s: Settings, model: str):
    from gensim.corpora import Dictionary
    letters, chunks, emb = data.load_cache(s)
    mask = data.fit_mask(model, letters, chunks, s)
    docs = chunks.text[mask].tolist()
    E = emb[mask]
    print(f"[evaluate:{model}] fitting sample: {len(docs)} chunks")
    print(chunks[mask].groupby("group").size().rename("fit chunks").to_string())
    tokens = tm.tokenize(docs)
    dictionary = Dictionary(tokens)

    n_neighbors, mcs_grid, seeds = s.grid()
    rows, labels = [], {}
    for nn, seed in itertools.product(n_neighbors, seeds):
        R = tm.umap_projection(s, model, E, nn, seed)
        for mcs in mcs_grid:
            t0 = time.time()
            m = _fit_bertopic(docs, R, mcs, s)
            lab = np.asarray(m.topics_)
            labels[(nn, mcs, seed)] = lab
            words = tm.topic_words(m, config.DIVERSITY_TOP_N)
            row = {"model": "BERTopic", "n_neighbors": nn, "min_cluster_size": mcs, "seed": seed,
                   "n_topics": len(words), "outliers": float((lab == -1).mean()),
                   **tm.evaluate_words(words, tokens, dictionary, s), "seconds": round(time.time() - t0, 1)}
            print("[evaluate:{}] nn={n_neighbors} mcs={min_cluster_size} seed={seed}: K={n_topics} "
                  "outliers={outliers:.2f} npmi={npmi:.3f} c_v={c_v:.3f} div={diversity:.2f}".format(model, **row))
            rows.append(row)

    runs = pd.DataFrame(rows)
    # stability: mean pairwise ARI of chunk assignments across seeds
    stab = []
    for nn, mcs in itertools.product(n_neighbors, mcs_grid):
        aris = [adjusted_rand_score(labels[(nn, mcs, a)], labels[(nn, mcs, b)])
                for a, b in itertools.combinations(seeds, 2)]
        stab.append({"n_neighbors": nn, "min_cluster_size": mcs, "ari_seeds": float(np.mean(aris)) if aris else np.nan})
    agg = (runs.groupby(["n_neighbors", "min_cluster_size"])
           [["n_topics", "outliers", "npmi", "c_v", "diversity"]].mean().reset_index()
           .merge(pd.DataFrame(stab), on=["n_neighbors", "min_cluster_size"]))

    best = select(agg)
    chosen = {"n_neighbors": int(best.n_neighbors), "min_cluster_size": int(best.min_cluster_size),
              "seed": int(seeds[0])}
    out = {"model": model, "selected": chosen, "metrics_mean_over_seeds": best.to_dict(),
           "rule": (f"max mean NPMI s.t. outliers <= {config.SELECT_MAX_OUTLIERS}, "
                    f"{config.SELECT_MIN_K} <= K <= {config.SELECT_MAX_K}; tie-break diversity"),
           "n_fit_chunks": int(len(docs))}

    if s.lda_baseline:
        k = int(round(best.n_topics))
        print(f"[evaluate:{model}] LDA baseline with K={k}")
        lda = lda_baseline(docs, tokens, dictionary, max(k, 2), s)
        out["lda_baseline"] = lda
        pd.DataFrame([lda]).to_csv(s.results_dir / f"eval_lda_{model}.csv", index=False)

    runs.to_csv(s.results_dir / f"eval_runs_{model}.csv", index=False)
    agg.to_csv(s.results_dir / f"eval_{model}.csv", index=False)
    (s.results_dir / f"selected_{model}.json").write_text(json.dumps(out, indent=2, default=float))
    _write_tex(agg, best, s, model)
    _plot(agg, best, s, model)
    print(f"[evaluate:{model}] selected {chosen}")
    print(agg.sort_values("npmi", ascending=False).to_string(index=False))


def _write_tex(agg, best, s, model):
    from report import df_to_tex
    t = agg.copy()
    t["sel"] = ((t.n_neighbors == best.n_neighbors) & (t.min_cluster_size == best.min_cluster_size)).map({True: "*", False: ""})
    t = t.rename(columns={"n_neighbors": "nn", "min_cluster_size": "mcs", "n_topics": "K",
                          "outliers": "Outl.", "npmi": "NPMI", "c_v": "$C_V$", "diversity": "Div.", "ari_seeds": "ARI"})
    df_to_tex(t, s.results_dir / f"eval_{model}.tex",
              caption=f"Automatic evaluation of the {model} model (means over seeds). * = selected.",
              label=f"tab:eval-{model}", floatfmt="%.3f")


def _plot(agg, best, s, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for nn, d in agg.groupby("n_neighbors"):
        d = d.sort_values("n_topics")
        axes[0].plot(d.n_topics, d.npmi, marker="o", label=f"n_neighbors={nn}")
        axes[1].plot(d.n_topics, d.diversity, marker="o", label=f"n_neighbors={nn}")
    for ax, col, name in ((axes[0], "npmi", "NPMI"), (axes[1], "diversity", "Topic diversity")):
        ax.scatter([best.n_topics], [best[col]], s=120, facecolors="none", edgecolors="k", zorder=5)
        ax.set_xlabel("number of topics (K)")
        ax.set_ylabel(name)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(s.results_dir / f"eval_{model}.pdf")
    plt.close(fig)
