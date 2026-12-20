"""Step 4: group-level analysis.

* representativeness (letters, words, form-letter campaigns per group)
* topic/theme shares per group: voice (each letter = 1), volume (each chunk = 1),
  voice with form-letter campaigns collapsed; bootstrap CIs over letters
* group differences: permutation test (generalised JS divergence), chi-square on
  dominant theme + Cramer's V, adjusted residual heatmap
* RQ2: alignment of each group with the AI Action Plan (JS distance, Spearman rho,
  bootstrap CIs, IND - REST difference), plan outlier share, soft-assignment check
* frequency overlap of topic words with the plan (the original LREC measure)
* joint <-> split topic matching (joint model only)
"""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, norm, spearmanr

import config
import data
import tm
from config import IND, Settings, group_name
from report import df_to_tex, load_labels

WEIGHTINGS = ("voice", "volume", "voice_dedup")
# palette (validated reference palette; light background, print)
C_REST, C_IND, C_PLAN, C_TEXT, C_GRID = "#257de0", "#f47230", "#191919", "#191919", "#d9d9d9"
DIVERGING = ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9c1c1d"]
SEQUENTIAL = ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": C_TEXT,
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    return plt


def jsd(p, q):
    return float(jensenshannon(p, q, base=2)) if p.sum() > 0 and q.sum() > 0 else np.nan


def _norm_rows(M):
    s = M.sum(-1, keepdims=True)
    return np.divide(M, s, out=np.zeros_like(M, dtype=float), where=s > 0)


def share(C, weighting):
    """C: letters x categories chunk counts (only letters with >= 1 assigned chunk)."""
    if weighting == "volume":
        return _norm_rows(C.sum(0))
    return _norm_rows(C).mean(0)


def boot_share(C, weighting, B, rng):
    n = len(C)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)     # B x n resampling weights
    if weighting == "volume":
        return _norm_rows(W @ C)
    return (W @ _norm_rows(C)) / n


def ci(x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def entropy(p):
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def gen_jsd(P, onehot):
    """Generalised JS divergence between group mean distributions, equal group weights."""
    G = _norm_rows(onehot.T @ P)
    return entropy(G.mean(0)) - np.mean([entropy(g) for g in G])


# --------------------------------------------------------------------------
def representativeness(letters, chunks, s):
    rows = []
    tot_l, tot_w = len(letters), letters.n_words.sum()
    for g, d in letters.groupby("group"):
        camp = d[d.campaign_size > 1]
        rows.append({"Group": group_name(g), "Letters": len(d), "% letters": 100 * len(d) / tot_l,
                     "Words": int(d.n_words.sum()), "% words": 100 * d.n_words.sum() / tot_w,
                     "Median words": float(d.n_words.median()), "Chunks": int(d.n_chunks.sum()),
                     "Campaigns": int(camp.campaign_id.nunique()), "Letters in campaigns": len(camp),
                     "Largest campaign": int(camp.campaign_size.max()) if len(camp) else 0,
                     "Letters after dedup": int(d.dedup_keep.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(s.results_dir / "representativeness.csv", index=False)
    df_to_tex(df[["Group", "Letters", "% letters", "Words", "% words", "Median words", "Campaigns",
                  "Letters in campaigns", "Letters after dedup"]],
              s.results_dir / "representativeness.tex",
              caption="Submissions per group: share of letters (voice) vs. share of words (volume), "
                      "and form-letter campaigns (exact and near-duplicate letters).",
              label="tab:representativeness", floatfmt="%.1f")
    # campaign size distribution
    camp = letters[letters.campaign_size > 1].drop_duplicates("campaign_id")
    camp.groupby("group").campaign_size.describe().to_csv(s.results_dir / "campaign_sizes.csv")
    return df


# --------------------------------------------------------------------------
def run(s: Settings, model: str):
    rng = np.random.default_rng(s.seed)
    letters, chunks, emb = data.load_cache(s)
    a = pd.read_parquet(s.results_dir / f"assignments_{model}.parquet")
    info = pd.read_csv(s.results_dir / f"topic_info_{model}.csv")
    themes = pd.read_csv(s.results_dir / f"themes_{model}.csv")
    final = json.loads((s.results_dir / f"final_{model}.json").read_text())
    topic_lab = load_labels(s.results_dir, model, "topic", dict(zip(info.topic, info.auto_label)))
    theme_lab = load_labels(s.results_dir, model, "theme", dict(zip(themes.theme, themes.auto_label)))
    summary = {"model": model, "n_topics": int(len(info)), "n_themes": int(len(themes)),
               "outliers_corpus": final["outliers_corpus_after"], "outliers_plan": final["outliers_plan_after"],
               "eval_keybert": final["eval_keybert"], "eval_ctfidf": final["eval_ctfidf"]}

    if model == "joint":
        representativeness(letters, chunks, s)

    corpus = a[a.source == "corpus"]
    plan = a[a.source == "plan"]
    L = letters[letters.letter_id.isin(corpus.letter_id)].sort_values("letter_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(L)), index=L.letter_id)

    # group definitions: each group, plus REST pooled if the model covers individuals and others
    groups = {g: (L.group == g).values for g in sorted(L.group.unique())}
    if IND in groups and len(groups) > 1:
        groups["REST"] = (L.group != IND).values

    plan_soft = None
    p_soft = s.results_dir / f"plan_softdist_{model}.npy"
    if p_soft.exists():
        plan_soft = np.load(p_soft)

    all_align, all_shares = [], []
    for level, col, cats, labels in (("theme", "theme", themes.theme.tolist(), theme_lab),
                                     ("topic", "topic", info.topic.tolist(), topic_lab)):
        cidx = {c: i for i, c in enumerate(cats)}
        K = len(cats)
        ok = corpus[col].isin(cidx)
        C = np.zeros((len(L), K))
        np.add.at(C, (pos.loc[corpus.letter_id[ok].values].values, corpus[col][ok].map(cidx).values), 1)
        has = C.sum(1) > 0

        # ---------------- shares per group / weighting ----------------
        boots, points = {}, {}
        for g, gm in groups.items():
            for w in WEIGHTINGS:
                m = gm & has & (L.dedup_keep.values if w == "voice_dedup" else True)
                if m.sum() == 0:
                    continue
                points[(g, w)] = share(C[m], w)
                boots[(g, w)] = boot_share(C[m], w, config.N_BOOT, rng)
                lo, hi = np.percentile(boots[(g, w)], [2.5, 97.5], axis=0)
                for k, c in enumerate(cats):
                    all_shares.append({"level": level, "group": g, "weighting": w, "category": c,
                                       "label": labels.get(c, str(c)), "share": points[(g, w)][k],
                                       "ci_low": lo[k], "ci_high": hi[k], "n_letters": int(m.sum())})

        # plan distribution (hard assignment; outlier chunks excluded and reported separately)
        pa = plan[plan[col].isin(cidx)][col].map(cidx).values
        Cp = np.zeros((len(pa), K))
        Cp[np.arange(len(pa)), pa] = 1
        p_plan = _norm_rows(Cp.sum(0)) if len(pa) else np.zeros(K)
        plan_boot = boot_share(Cp, "volume", config.N_BOOT, rng) if len(pa) else None
        lo, hi = (np.percentile(plan_boot, [2.5, 97.5], axis=0) if plan_boot is not None else (p_plan, p_plan))
        soft = None
        if plan_soft is not None and plan_soft.ndim == 2 and plan_soft.shape[1] == len(info):
            soft_topic = _norm_rows(plan_soft.mean(0)) if plan_soft.size else None
            if soft_topic is not None:
                topics_sorted = sorted(info.topic)
                if level == "topic":
                    soft = np.array([soft_topic[topics_sorted.index(t)] for t in cats])
                else:
                    th = info.set_index("topic").theme
                    soft = np.array([sum(soft_topic[topics_sorted.index(t)] for t in topics_sorted if th[t] == c)
                                     for c in cats])
        for k, c in enumerate(cats):
            all_shares.append({"level": level, "group": "action_plan", "weighting": "chunks", "category": c,
                               "label": labels.get(c, str(c)), "share": p_plan[k], "ci_low": lo[k],
                               "ci_high": hi[k], "n_letters": int(len(pa)),
                               "soft_share": soft[k] if soft is not None else np.nan})

        # ---------------- RQ2: alignment with the plan ----------------
        if plan_boot is not None:
            jsd_boot = {}
            for (g, w), p in points.items():
                bj = np.array([jsd(boots[(g, w)][b], plan_boot[b]) for b in range(config.N_BOOT)])
                br = np.array([spearmanr(boots[(g, w)][b], plan_boot[b])[0] for b in range(config.N_BOOT)])
                jsd_boot[(g, w)] = bj
                all_align.append({"level": level, "group": g, "weighting": w, "js_distance": jsd(p, p_plan),
                                  "js_ci_low": ci(bj)[0], "js_ci_high": ci(bj)[1],
                                  "spearman": float(spearmanr(p, p_plan)[0]),
                                  "rho_ci_low": ci(br)[0], "rho_ci_high": ci(br)[1],
                                  "js_distance_soft_plan": jsd(p, soft) if soft is not None else np.nan})
            if "REST" in groups:
                for w in WEIGHTINGS:
                    if (IND, w) in jsd_boot and ("REST", w) in jsd_boot:
                        d = jsd_boot[(IND, w)] - jsd_boot[("REST", w)]
                        all_align.append({"level": level, "group": "IND - REST", "weighting": w,
                                          "js_distance": jsd(points[(IND, w)], p_plan) - jsd(points[("REST", w)], p_plan),
                                          "js_ci_low": ci(d)[0], "js_ci_high": ci(d)[1]})

        # ---------------- group differences (tests) ----------------
        test_groups = [g for g in groups if g != "REST" and (L.group == g).sum() >= config.MIN_LETTERS_FOR_TESTS]
        if len(test_groups) >= 2:
            m = has & L.group.isin(test_groups).values
            P = _norm_rows(C[m])
            gl = L.group.values[m]
            onehot = (gl[:, None] == np.array(test_groups)[None, :]).astype(float)
            stat = gen_jsd(P, onehot)
            perm = np.array([gen_jsd(P, onehot[rng.permutation(len(P))]) for _ in range(config.N_PERM)])
            p_perm = (1 + (perm >= stat).sum()) / (1 + config.N_PERM)
            dom = C[m].argmax(1)
            tab = pd.crosstab(gl, dom)
            chi2, p_chi, dof, _ = chi2_contingency(tab.values)
            cramer = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
            summary[f"tests_{level}"] = {"groups": test_groups, "gen_jsd": float(stat), "perm_p": float(p_perm),
                                         "chi2": float(chi2), "dof": int(dof), "chi2_p": float(p_chi),
                                         "cramers_v": float(cramer), "n_letters": int(m.sum())}
            # adjusted standardised residuals on the soft letter-mass table
            O = onehot.T @ P
            N = O.sum()
            r, c_ = O.sum(1, keepdims=True), O.sum(0, keepdims=True)
            E = r * c_ / N
            with np.errstate(divide="ignore", invalid="ignore"):
                R = (O - E) / np.sqrt(E * (1 - r / N) * (1 - c_ / N))
            zcrit = norm.ppf(1 - 0.05 / (2 * R.size))
            res = pd.DataFrame(R, index=[group_name(g) for g in test_groups],
                               columns=[labels.get(c, str(c)) for c in cats])
            res.to_csv(s.results_dir / f"residuals_{level}_{model}.csv")
            _heatmap_residuals(res, zcrit, s.results_dir / f"fig_residuals_{level}_{model}.pdf", level)

            # pairwise JS distances between groups (voice)
            pw = []
            for i, g1 in enumerate(test_groups):
                for g2 in test_groups[i + 1:]:
                    bj = [jsd(boots[(g1, "voice")][b], boots[(g2, "voice")][b]) for b in range(config.N_BOOT)]
                    pw.append({"level": level, "group1": g1, "group2": g2,
                               "js_distance": jsd(points[(g1, "voice")], points[(g2, "voice")]),
                               "ci_low": ci(bj)[0], "ci_high": ci(bj)[1]})
            pd.DataFrame(pw).to_csv(s.results_dir / f"pairwise_{level}_{model}.csv", index=False)

    shares = pd.DataFrame(all_shares)
    align = pd.DataFrame(all_align)
    shares.to_csv(s.results_dir / f"shares_{model}.csv", index=False)
    align.to_csv(s.results_dir / f"alignment_{model}.csv", index=False)
    if len(align):
        t = align[(align.level == "theme")].copy()
        t["group"] = t.group.map(lambda g: group_name(g) if g != "IND - REST" else g)
        df_to_tex(t[["group", "weighting", "js_distance", "js_ci_low", "js_ci_high", "spearman"]]
                  .rename(columns={"group": "Group", "weighting": "Weighting", "js_distance": "JS dist.",
                                   "js_ci_low": "CI low", "js_ci_high": "CI high", "spearman": "$\\rho$"}),
                  s.results_dir / f"alignment_{model}.tex",
                  caption="Alignment of each group's theme distribution with the AI Action Plan "
                          "(JS distance, lower = closer; 95\\% bootstrap CIs).", label=f"tab:alignment-{model}")
        summary["alignment_theme"] = t.to_dict(orient="records")
        _fig_alignment(align, s.results_dir / f"fig_alignment_{model}.pdf")
        _fig_scatter(shares, theme_lab, s.results_dir / f"fig_plan_vs_groups_{model}.pdf")
    _fig_share_heatmap(shares, "topic", s.results_dir / f"fig_topic_shares_{model}.pdf")
    _top_topics(shares, info, s, model)
    summary["freq_overlap"] = _freq_overlap(info, shares, s, model)
    if model == "joint":
        summary["matching"] = _matching(chunks, emb, a, info, s)
    (s.results_dir / f"summary_{model}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"[analyze:{model}] done")
    for k in ("tests_theme", "tests_topic"):
        if k in summary:
            print(f"  {k}: {summary[k]}")
    if len(align):
        print(align[align.level == "theme"].to_string(index=False))


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def _top_topics(shares, info, s, model, n=10):
    words = info.set_index("topic").keybert_words
    t = shares[(shares.level == "topic") & (shares.weighting == "voice")]
    out = []
    for g, d in t.groupby("group"):
        d = d.sort_values("share", ascending=False).head(n)
        for rank, r in enumerate(d.itertuples(), 1):
            out.append({"group": g, "rank": rank, "topic": r.category, "label": r.label, "share": r.share,
                        "ci_low": r.ci_low, "ci_high": r.ci_high, "words": words.get(r.category, "")})
    out = pd.DataFrame(out)
    out.to_csv(s.results_dir / f"top_topics_{model}.csv", index=False)
    for g in (IND, "REST"):
        d = out[out.group == g]
        if len(d):
            df_to_tex(d[["label", "share", "words"]].rename(columns={"label": "Topic", "share": "Share", "words": "Words"}),
                      s.results_dir / f"top_topics_{g}_{model}.tex",
                      caption=f"Ten most prevalent topics for {group_name(g)} (voice weighting).",
                      label=f"tab:top-{g.lower()}-{model}")


def _freq_overlap(info, shares, s, model):
    """Original LREC measure: summed AI Action Plan frequency of each topic's top-10 words."""
    plan_text = (s.cache_dir / "action_plan_clean.txt").read_text(encoding="utf-8")
    counts = Counter(tm.tokenize([plan_text])[0])
    rows = []
    plan_share = shares[(shares.level == "topic") & (shares.group == "action_plan")].set_index("category").share
    for r in info.itertuples():
        for kind, ws in (("ctfidf", r.ctfidf_words), ("keybert", r.keybert_words)):
            ws = [w.strip() for w in str(ws).split(",") if w.strip()]
            rows.append({"topic": r.topic, "label": r.auto_label, "words_from": kind,
                         "freq_score": sum(counts.get(w, 0) for w in ws),
                         "overlapping_words": ", ".join(f"{w} ({counts[w]})" for w in ws if counts.get(w, 0)),
                         "plan_share": plan_share.get(r.topic, 0.0)})
    df = pd.DataFrame(rows)
    df.to_csv(s.results_dir / f"freq_overlap_{model}.csv", index=False)
    out = {}
    for kind, d in df.groupby("words_from"):
        out[f"spearman_freq_vs_plan_share_{kind}"] = float(spearmanr(d.freq_score, d.plan_share)[0])
    # replicate the LREC figure: top-10 topics of IND and of REST, ranked by frequency score
    t = shares[(shares.level == "topic") & (shares.weighting == "voice")]
    sc = df[df.words_from == "ctfidf"].set_index("topic").freq_score
    bars = []
    for g, colr in ((IND, C_IND), ("REST", C_REST)):
        top = t[t.group == g].sort_values("share", ascending=False).head(10)
        bars += [(r.label, sc.get(r.category, 0), colr, g) for r in top.itertuples()]
    if bars:
        plt = _plt()
        bars = sorted(bars, key=lambda x: x[1])
        fig, ax = plt.subplots(figsize=(6, 0.2 * len(bars) + 1))
        ax.barh(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars], height=0.7,
                edgecolor="white", linewidth=1)
        ax.set_yticks(range(len(bars)))
        ax.set_yticklabels([f"{b[0]} [{'IND' if b[3] == IND else 'REST'}]" for b in bars], fontsize=6)
        ax.set_xlabel("summed frequency of topic words in the AI Action Plan")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=C_IND, label="top-10 topic of Individuals"),
                           Patch(color=C_REST, label="top-10 topic of REST")], frameon=False, loc="lower right")
        ax.grid(axis="x", color=C_GRID, lw=0.5)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(s.results_dir / f"fig_freq_overlap_{model}.pdf")
        plt.close(fig)
    return out


def _matching(chunks, emb, a, info, s):
    """Match each topic of the IND / REST split models to its nearest joint topic."""
    from sklearn.metrics import adjusted_mutual_info_score

    def cents(assign):
        d = assign[(assign.source == "corpus") & (assign.topic >= 0)]
        ts = sorted(d.topic.unique())
        C = np.stack([emb[d.chunk_id[d.topic == t].values].mean(0) for t in ts])
        return ts, C / np.linalg.norm(C, axis=1, keepdims=True)

    jt, JC = cents(a)
    jlab = info.set_index("topic").auto_label
    out = {}
    for split in ("ind", "rest"):
        p = s.results_dir / f"assignments_{split}.parquet"
        if not p.exists():
            continue
        sa = pd.read_parquet(p)
        sinfo = pd.read_csv(s.results_dir / f"topic_info_{split}.csv").set_index("topic")
        st, SC = cents(sa)
        sim = SC @ JC.T
        best = sim.argmax(1)
        m = pd.DataFrame({"split_topic": st, "split_label": [sinfo.auto_label.get(t, "") for t in st],
                          "joint_topic": [jt[b] for b in best], "joint_label": [jlab.get(jt[b], "") for b in best],
                          "cosine": sim[np.arange(len(st)), best]})
        m.to_csv(s.results_dir / f"match_{split}_to_joint.csv", index=False)
        both = sa[sa.source == "corpus"].merge(a[a.source == "corpus"][["chunk_id", "topic"]], on="chunk_id",
                                               suffixes=("_split", "_joint"))
        out[split] = {"n_split_topics": len(st),
                      "share_matched": float((m.cosine >= config.MATCH_SIM_THRESHOLD).mean()),
                      "n_joint_topics_hit": int(m.joint_topic.nunique()),
                      "ami_chunks": float(adjusted_mutual_info_score(both.topic_split, both.topic_joint))}
    if out:
        (s.results_dir / "matching_summary.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------
# figures (static PDF for print: no hover layer; labels carry identity)
# --------------------------------------------------------------------------
def _heatmap_residuals(res, zcrit, path, level):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    plt = _plt()
    vmax = max(np.nanmax(np.abs(res.values)), zcrit + 1)
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(max(5, 0.35 * res.shape[1] + 2), 0.35 * res.shape[0] + 1.8))
    im = ax.imshow(res.values, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.set_xticks(range(res.shape[1]))
    ax.set_xticklabels(res.columns, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(res.shape[0]))
    ax.set_yticklabels(res.index)
    if res.shape[1] <= 20:
        for i in range(res.shape[0]):
            for j in range(res.shape[1]):
                v = res.values[i, j]
                ax.text(j, i, f"{int(round(v)) if np.isfinite(v) else ''}{'*' if abs(v) > zcrit else ''}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 0.6 * vmax else C_TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("adjusted residual (+ over-, − under-represented)")
    ax.set_title(f"Group × {level}: * = |residual| > {zcrit:.1f} (Bonferroni, α=.05)", fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_alignment(align, path):
    plt = _plt()
    d = align[(align.level == "theme") & (align.group != "IND - REST") & align.weighting.isin(["voice", "volume"])]
    groups = [g for g in d.group.unique()]
    fig, ax = plt.subplots(figsize=(5, 0.4 * len(groups) + 1))
    for k, (w, colr, mk) in enumerate((("voice", C_IND, "o"), ("volume", C_REST, "s"))):
        e = d[d.weighting == w].set_index("group").reindex(groups)
        y = np.arange(len(groups)) + (k - 0.5) * 0.25
        ax.errorbar(e.js_distance, y, xerr=[e.js_distance - e.js_ci_low, e.js_ci_high - e.js_distance],
                    fmt=mk, color=colr, ms=5, lw=1.2, capsize=0, label=f"{w} (each {'letter' if w == 'voice' else 'chunk'} = 1)")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([group_name(g) for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("JS distance to the AI Action Plan (themes; lower = closer)")
    ax.grid(axis="x", color=C_GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_scatter(shares, theme_lab, path):
    plt = _plt()
    t = shares[shares.level == "theme"]
    plan = t[t.group == "action_plan"].set_index("category").share
    fig, ax = plt.subplots(figsize=(4.2, 4))
    mx = 0
    for g, colr, mk in ((IND, C_IND, "o"), ("REST", C_REST, "s")):
        d = t[(t.group == g) & (t.weighting == "voice")].set_index("category")
        if d.empty:
            continue
        x, y = d.share, plan.reindex(d.index).fillna(0)
        ax.scatter(x, y, s=40, color=colr, marker=mk, edgecolor="white", linewidth=1.5,
                   label=group_name(g), zorder=3)
        mx = max(mx, x.max(), y.max())
        for c in d.index:   # label each sizeable theme once, at the REST point
            if g == "REST" and max(x[c], y[c], t[(t.group == IND) & (t.category == c)].share.max()) >= 0.05:
                ax.annotate(theme_lab.get(c, str(c)), (x[c], y[c]), fontsize=5.5, xytext=(3, 3),
                            textcoords="offset points", color=C_TEXT)
    ax.plot([0, mx * 1.05], [0, mx * 1.05], ls="--", c="#9c9c9c", lw=0.8)
    ax.set_xlabel("theme share in submissions (voice)")
    ax.set_ylabel("theme share in AI Action Plan")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(color=C_GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_share_heatmap(shares, level, path):
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    t = shares[(shares.level == level) & ((shares.weighting == "voice") | (shares.group == "action_plan"))]
    M = t.pivot_table(index="label", columns="group", values="share", sort=False)
    order = [g for g in list(config.GROUP_NAMES) if g in M.columns]
    M = M[order]
    fig, ax = plt.subplots(figsize=(0.6 * M.shape[1] + 3.5, 0.2 * M.shape[0] + 1.5))
    im = ax.imshow(M.values, cmap=LinearSegmentedColormap.from_list("seq", SEQUENTIAL), aspect="auto", vmin=0)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([group_name(g) for g in M.columns], rotation=45, ha="right")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label("share (voice; plan: chunks)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
