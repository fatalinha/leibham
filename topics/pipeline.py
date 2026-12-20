"""Entry point.

    python pipeline.py all                      # embed -> evaluate -> fit -> analyze, models joint/ind/rest
    python pipeline.py evaluate --models joint  # one step, one model
    python pipeline.py fit analyze              # re-fit with manual overrides from config.py, re-analyse
    python pipeline.py all --sample 500 --quick --embed-model sentence-transformers/all-MiniLM-L6-v2 --out /tmp/smoke

See README.md.
"""
import argparse
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from config import Settings

STEPS = ("embed", "evaluate", "fit", "analyze")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=STEPS + ("all",))
    ap.add_argument("--models", nargs="+", default=["ind", "rest", "joint"], choices=["joint", "ind", "rest"],
                    help="joint is analysed last because it is matched against the split models")
    ap.add_argument("--out", dest="out_dir", help="output directory (cache/, results/, models/)")
    ap.add_argument("--corpus", dest="corpus_csv")
    ap.add_argument("--plan", dest="plan_txt")
    ap.add_argument("--embed-model")
    ap.add_argument("--chunk-words", type=int)
    ap.add_argument("--group-cap", type=int)
    ap.add_argument("--sample", type=int, help="stratified sample of N letters (smoke test)")
    ap.add_argument("--quick", action="store_true", help="small grid")
    ap.add_argument("--no-lda", action="store_true", help="skip the LDA baseline")
    ap.add_argument("--force", action="store_true", help="re-embed even if the cache is up to date")
    args = ap.parse_args()

    s = Settings.from_args(args)
    s.make_dirs()
    steps = STEPS if "all" in args.steps else [st for st in STEPS if st in args.steps]
    models = sorted(args.models, key=lambda m: m == "joint")      # joint last
    print(f"[pipeline] steps={list(steps)} models={models} out={s.out_dir} n_jobs={s.n_jobs}")

    for step in steps:
        t0 = time.time()
        if step == "embed":
            import embed
            embed.run(s, force=args.force)
        else:
            mod = __import__(step)
            for m in models:
                mod.run(s, m)
        print(f"[pipeline] {step} finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
