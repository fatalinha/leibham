"""Step 3: fit the final BERTopic model with the selected configuration, apply
it to all chunks (incl. the AI Action Plan), reassign outliers, cut the topic
hierarchy into themes, and write topic tables."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

import config
import data
import tm
from config import Settings
from report import df_to_tex


def chosen_config(s: Settings, model: str) -> dict:
    if config.OVERRIDES.get(model):
        print(f"[fit:{model}] using manual override from config.py")
        return dict(config.OVERRIDES[model])
    p = s.results_dir / f"selected_{model}.json"
    if not p.exists():
        raise SystemExit(f"No {p.name}: run the 'evaluate' step or set config.OVERRIDES['{model}']")
    return json.loads(p.read_text())["selected"]


def centroids(E: np.ndarray, labels: np.ndarray, topics) -> np.ndarray:
    C = np.stack([E[labels == t].mean(0) for t in topics])
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)


def run(s: Settings, model: str):
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired
    from gensim.corpora import Dictionary
    from embed import get_encoder

    letters, chunks, emb = data.load_cache(s)
    cfg = chosen_config(s, model)
    fit_m = data.fit_mask(model, letters, chunks, s)
    app_m = data.apply_mask(model, chunks)
    docs_fit, E_fit = chunks.text[fit_m].tolist(), emb[fit_m]
    print(f"[fit:{model}] config {cfg}; fitting on {len(docs_fit)} chunks, applying to {app_m.sum()}")

    # 1. fit (projection identical to the evaluation grid)
    umap_model = tm.make_umap(cfg["n_neighbors"], cfg["seed"])
    umap_model.fit(E_fit)
    encoder = get_encoder(s)
    keybert = KeyBERTInspired(top_n_words=config.DIVERSITY_TOP_N)
    topic_model = BERTopic(embedding_model=encoder, umap_model=tm.FixedUMAP(umap_model, E_fit),
                           hdbscan_model=tm.make_hdbscan(cfg["min_cluster_size"], s),
                           vectorizer_model=tm.make_vectorizer(), representation_model={"KeyBERT": keybert},
                           top_n_words=config.DIVERSITY_TOP_N, calculate_probabilities=False, verbose=True)
    topic_model.fit(docs_fit, embeddings=E_fit)
    fit_labels = np.asarray(topic_model.topics_)
    topics = sorted(t for t in set(fit_labels) if t != -1)
    print(f"[fit:{model}] {len(topics)} topics, outliers in fitting sample: {(fit_labels == -1).mean():.3f}")

    # 2. apply to all chunks of this model (+ the plan)
    idx_app = np.where(app_m)[0]
    raw = np.full(len(chunks), -2)                     # -2 = not part of this model
    raw[np.where(fit_m)[0]] = fit_labels
    new = app_m & ~fit_m
    if new.any():
        pred, _ = topic_model.transform(chunks.text[new].tolist(), embeddings=emb[new])
        raw[np.where(new)[0]] = np.asarray(pred)

    # 3. outlier reassignment: nearest topic centroid if similar enough
    C = centroids(E_fit, fit_labels, topics)
    own_sim = np.einsum("ij,ij->i", E_fit[fit_labels != -1],
                        C[np.searchsorted(topics, fit_labels[fit_labels != -1])])
    thr = float(np.percentile(own_sim, config.OUTLIER_SIM_PERCENTILE))
    final = raw.copy()
    out_idx = idx_app[raw[idx_app] == -1]
    if len(out_idx):
        sims = emb[out_idx] @ C.T
        best = sims.argmax(1)
        ok = sims[np.arange(len(out_idx)), best] >= thr
        final[out_idx[ok]] = np.asarray(topics)[best[ok]]
    is_plan = (chunks.source == "plan").values
    corpus_app = app_m & ~is_plan
    stats = {
        "config": cfg, "n_topics": len(topics), "n_fit_chunks": int(fit_m.sum()),
        "outlier_sim_threshold": thr,
        "outliers_fit_before": float((fit_labels == -1).mean()),
        "outliers_corpus_before": float((raw[corpus_app] == -1).mean()),
        "outliers_corpus_after": float((final[corpus_app] == -1).mean()),
        "outliers_plan_before": float((raw[is_plan] == -1).mean()),
        "outliers_plan_after": float((final[is_plan] == -1).mean()),
    }
    print(f"[fit:{model}] outliers corpus {stats['outliers_corpus_before']:.3f} -> {stats['outliers_corpus_after']:.3f}; "
          f"plan {stats['outliers_plan_before']:.3f} -> {stats['outliers_plan_after']:.3f}")

    # 4. recompute representations on the fitting sample with the reassigned labels
    fit_final = final[fit_m]
    topic_model.update_topics(docs_fit, topics=fit_final.tolist(), vectorizer_model=tm.make_vectorizer(),
                              representation_model={"KeyBERT": keybert}, top_n_words=config.DIVERSITY_TOP_N)
    main_words = tm.topic_words(topic_model, config.DIVERSITY_TOP_N)
    kb_words = tm.topic_words(topic_model, config.DIVERSITY_TOP_N, aspect="KeyBERT")

    # 5. evaluation of the final model (fitting sample)
    tokens = tm.tokenize(docs_fit)
    dictionary = Dictionary(tokens)
    stats["eval_ctfidf"] = tm.evaluate_words(main_words, tokens, dictionary, s)
    stats["eval_keybert"] = tm.evaluate_words(kb_words, tokens, dictionary, s)

    # 6. themes: Ward clustering of topic centroids (full embedding space), cut into N_THEMES
    C_final = centroids(E_fit, fit_final, topics)
    n_themes = min(config.N_THEMES, len(topics))
    Z = linkage(C_final, method="ward")
    theme_of = dict(zip(topics, fcluster(Z, t=n_themes, criterion="maxclust") - 1))
    np.save(s.results_dir / f"linkage_{model}.npy", Z)

    # 7. plan: soft topic distribution as a robustness check (BERTopic approximate_distribution)
    plan_docs = chunks.text[is_plan].tolist()
    try:
        distr, _ = topic_model.approximate_distribution(plan_docs, window=4, stride=1)
        np.save(s.results_dir / f"plan_softdist_{model}.npy", np.asarray(distr))
    except Exception as e:                            # robustness check only; do not fail the run
        print(f"[fit:{model}] approximate_distribution failed: {e}")

    # 8. outputs
    a = chunks.loc[app_m, ["chunk_id", "letter_id", "group", "source"]].copy()
    a["in_fit"] = fit_m[app_m]
    a["topic_raw"] = raw[app_m]
    a["topic"] = final[app_m]
    a["theme"] = a.topic.map(theme_of).fillna(-1).astype(int)
    a.to_parquet(s.results_dir / f"assignments_{model}.parquet", index=False)

    rep_docs = topic_model.get_representative_docs()
    size_fit = pd.Series(fit_final).value_counts()
    size_all = a[a.source == "corpus"].topic.value_counts()
    info = pd.DataFrame({
        "topic": topics,
        "auto_label": [f"{t}: " + " / ".join(kb_words.get(t, main_words.get(t, []))[:3]) for t in topics],
        "theme": [theme_of[t] for t in topics],
        "n_fit_chunks": [int(size_fit.get(t, 0)) for t in topics],
        "n_corpus_chunks": [int(size_all.get(t, 0)) for t in topics],
        "keybert_words": [", ".join(kb_words.get(t, [])[:config.TOP_N_WORDS]) for t in topics],
        "ctfidf_words": [", ".join(main_words.get(t, [])[:config.TOP_N_WORDS]) for t in topics],
        "representative_doc": [(rep_docs.get(t) or [""])[0][:300] for t in topics],
    })
    info.to_csv(s.results_dir / f"topic_info_{model}.csv", index=False)

    themes = []
    for th in sorted(set(theme_of.values())):
        members = [t for t in topics if theme_of[t] == th]
        score = {}
        for t in members:   # theme words: c-TF-IDF scores summed over member topics
            for w, v in topic_model.get_topic(t)[:config.DIVERSITY_TOP_N]:
                if w:
                    score[w] = score.get(w, 0) + v * size_fit.get(t, 0)
        top = [w for w, _ in sorted(score.items(), key=lambda x: -x[1])]
        themes.append({"theme": th, "auto_label": f"T{th}: " + " / ".join(top[:3]),
                       "topics": " ".join(map(str, members)), "words": ", ".join(top[:config.TOP_N_WORDS])})
    themes = pd.DataFrame(themes)
    themes.to_csv(s.results_dir / f"themes_{model}.csv", index=False)

    # label templates: copy to topic_labels_<model>.csv / theme_labels_<model>.csv and fill 'label'
    info[["topic", "auto_label", "keybert_words"]].rename(columns={"topic": "id"}).assign(label="") \
        .to_csv(s.results_dir / f"topic_labels_{model}.template.csv", index=False)
    themes[["theme", "auto_label", "words"]].rename(columns={"theme": "id"}).assign(label="") \
        .to_csv(s.results_dir / f"theme_labels_{model}.template.csv", index=False)

    top = info.sort_values("n_corpus_chunks", ascending=False)
    df_to_tex(top[["auto_label", "theme", "n_corpus_chunks", "keybert_words"]]
              .rename(columns={"auto_label": "Topic", "theme": "Theme", "n_corpus_chunks": "Chunks",
                               "keybert_words": "Words"}),
              s.results_dir / f"topics_{model}.tex", caption=f"Topics of the {model} model.",
              label=f"tab:topics-{model}")
    (s.results_dir / f"final_{model}.json").write_text(json.dumps(stats, indent=2, default=float))
    _dendrogram(Z, topics, info, n_themes, s, model)
    try:
        hier = topic_model.hierarchical_topics(docs_fit)
        topic_model.visualize_hierarchy(hierarchical_topics=hier).write_html(str(s.results_dir / f"hierarchy_{model}.html"))
    except Exception as e:
        print(f"[fit:{model}] BERTopic hierarchy visualisation skipped: {e}")

    topic_model.save(str(s.models_dir / model), serialization="safetensors", save_ctfidf=True,
                     save_embedding_model=s.embed_model)
    print(f"[fit:{model}] done: {json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, default=float)}")


def _dendrogram(Z, topics, info, n_themes, s, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram
    labels = info.set_index("topic").auto_label.reindex(topics).tolist()
    # colour threshold that yields exactly n_themes clusters
    thr = Z[-(n_themes - 1), 2] if n_themes > 1 else Z[-1, 2] + 1
    fig, ax = plt.subplots(figsize=(7, max(3, 0.22 * len(topics))))
    dendrogram(Z, labels=labels, orientation="left", color_threshold=thr, ax=ax, leaf_font_size=7)
    ax.axvline(thr, ls="--", c="grey", lw=0.8)
    ax.set_xlabel("Ward distance between topic centroids")
    fig.tight_layout()
    fig.savefig(s.results_dir / f"dendrogram_{model}.pdf")
    plt.close(fig)
