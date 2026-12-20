# Topic modelling pipeline (MultiDems version)

Replaces `../bertopic-modelling.py`, which is kept for reference. The pipeline:

1. **embed**: splits every letter (and the AI Action Plan) into chunks of at most 120 words, embeds them once with `all-mpnet-base-v2` on the GPU, and detects form-letter campaigns (exact and near-duplicate letters).
2. **evaluate**: runs a grid search over UMAP `n_neighbors` × HDBSCAN `min_cluster_size` × 3 seeds. Each run is scored on NPMI, C_v, topic diversity, outlier share, and seed stability (ARI), plus an LDA baseline. The configuration is then chosen with a rule fixed in advance (`config.py`).
3. **fit**: fits the final model on the fitting sample and applies it to all chunks and the Action Plan. Outliers are reassigned when they are close enough to a topic. The topic hierarchy is cut into themes.
4. **analyze**: produces group shares (voice and volume, with and without form letters, with bootstrap CIs), significance tests and effect sizes, alignment with the Action Plan (JS distance and Spearman ρ with CIs), the frequency overlap, and the joint↔split topic matching.

There are three models: `joint` (all groups; fitted on a balanced, deduplicated sample), `ind` (individuals only), and `rest` (all other groups).

## Files

| file | purpose |
|---|---|
| `config.py` | every methodological parameter, the grid, the selection rule, and manual overrides |
| `data.py` | loading, chunking, Action Plan cleaning, form-letter detection, fitting samples |
| `embed.py`, `evaluate.py`, `fit.py`, `analyze.py` | the four steps |
| `tm.py`, `report.py` | helpers (metrics, UMAP/HDBSCAN, LaTeX tables, labels) |
| `pipeline.py` | entry point |
| `compare_runs.py` | compares the main conclusions across sensitivity runs |
| `requirements.txt`, `setup_env.sh`, `run_topics.slurm` | cluster setup and job |

## Running on the cluster (Slurm, 1 GPU)

1. **Copy the project** to the cluster, keeping its layout: the code expects `data/AI_corpus.csv` and `data/Winning the Race AMERICA.txt` two levels above `code/topics/`. To point elsewhere, use `--corpus` and `--plan` (add them to `EXTRA_ARGS`) or set `LEIBHAM_ROOT`.
   ```bash
   rsync -av Leibham/ user@cluster:~/Leibham/
   ```
2. **Create the environment once, on the login node**, because it needs internet. Edit the `# EDIT` lines first (`module load python`, venv location):
   ```bash
   cd ~/Leibham/code/topics
   bash setup_env.sh
   ```
   If the GPU driver is older than CUDA 12, run `TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash setup_env.sh` instead.
3. **Edit the `#SBATCH` lines** in `run_topics.slurm` (partition, account; time if needed). Then submit:
   ```bash
   mkdir -p logs
   sbatch run_topics.slurm
   squeue -u $USER                 # check the queue
   tail -f logs/leibham-topics-<jobid>.out
   ```
   Expected runtime is about 3–6 hours, nearly all of it in the evaluation grids, which run on the CPUs. Only embedding and KeyBERT use the GPU. The job asks for 12 h.
4. **Optional sensitivity runs**, each written to its own folder:
   ```bash
   sbatch --export=ALL,TAG=cw200,EXTRA_ARGS="--chunk-words 200" run_topics.slurm
   sbatch --export=ALL,TAG=nocap,EXTRA_ARGS="--group-cap 0 --models joint" run_topics.slurm
   python compare_runs.py output_main output_cw200 output_nocap
   ```
5. **Send back** the `results_main_<date>/` folder. It contains only small CSV, JSON, PDF, and TeX files. The `output_main/cache/` and `models/` folders stay on the cluster.

### Local smoke test (CPU, about 10 minutes)
```bash
python pipeline.py all --sample 500 --quick --embed-model sentence-transformers/all-MiniLM-L6-v2 --out /tmp/smoke
```
On a sample, groups with fewer than 20 letters are left out of the significance tests, so the tests may not appear.

## After the run: labels and manual choices

- **Topic and theme names.** `fit` writes `results/topic_labels_<model>.template.csv` and `theme_labels_<model>.template.csv`. Copy each to `topic_labels_<model>.csv` or `theme_labels_<model>.csv`, fill in the `label` column (use `keybert_words` and `representative_doc` in `topic_info_<model>.csv`), and rerun only the analysis: `sbatch --export=ALL,STEPS=analyze run_topics.slurm`. The figures and tables then use your labels.
- **Overriding the selected configuration.** The automatic choice is in `results/selected_<model>.json`. To use another configuration from `eval_<model>.csv`, set `OVERRIDES["joint"] = {"n_neighbors": 15, "min_cluster_size": 60, "seed": 0}` in `config.py` and run `STEPS="fit analyze"`. Report this in the paper if you do it.

## Outputs (`results/`) → paper

| output | use in the paper |
|---|---|
| `representativeness.tex` | new Table 1: letters vs words per group, form-letter campaigns |
| `eval_<model>.tex/.pdf`, `eval_lda_<model>.csv`, `selected_<model>.json` | appendix: automatic evaluation, selected configuration, LDA baseline |
| `final_<model>.json` | number of topics, outlier rates before and after reassignment (corpus and plan), final NPMI, C_v, diversity |
| `topics_<model>.tex`, `topic_info_<model>.csv`, `themes_<model>.csv`, `dendrogram_<model>.pdf` | topic tables (replace Tables 2–3) and the topic → theme hierarchy |
| `top_topics_individuals_joint.tex`, `top_topics_REST_joint.tex` | top 10 topics for IND and REST, as in the LREC tables, now with shares |
| `fig_residuals_theme_joint.pdf`, `residuals_*.csv` | **replaces Fig. 1**: which groups over- or under-use which themes (Bonferroni-marked) |
| `summary_joint.json` → `tests_theme` / `tests_topic` | permutation test (generalised JSD), χ², Cramér's V |
| `pairwise_theme_joint.csv` | JS distance between each pair of groups, with CIs |
| `fig_alignment_joint.pdf`, `alignment_joint.tex/.csv` | **RQ2, replaces Fig. 2**: distance of each group to the Action Plan, voice vs volume; the `IND - REST` rows give the difference with its CI |
| `fig_plan_vs_groups_joint.pdf` | RQ2: theme share in submissions vs in the plan |
| `shares_joint.csv` | every share, with CIs (`soft_share` = plan under soft assignment) |
| `fig_freq_overlap_joint.pdf`, `freq_overlap_joint.csv` | the LREC frequency measure, recomputed, and its agreement with the topic mapping (`summary_joint.json` → `freq_overlap`) |
| `match_ind_to_joint.csv`, `match_rest_to_joint.csv`, `matching_summary.json` | robustness: do the split models find the same topics as the joint model? |
| `fig_topic_shares_<model>.pdf` | appendix: full topic × group share heatmap |
