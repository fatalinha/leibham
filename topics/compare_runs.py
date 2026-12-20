"""Compare the main conclusions across runs with different settings
(e.g. chunk size 120 vs 200, group cap 4000 vs none). Topics differ between
runs, so only run-level quantities are compared.

    python compare_runs.py output output_cw200 output_nocap
"""
import json
import sys
from pathlib import Path

import pandas as pd

rows = []
for d in sys.argv[1:]:
    res = Path(d) / "results"
    sm = json.loads((res / "summary_joint.json").read_text())
    al = pd.read_csv(res / "alignment_joint.csv")
    al = al[(al.level == "theme")]
    row = {"run": d, "K": sm["n_topics"], "outliers": sm["outliers_corpus"],
           "npmi": sm["eval_keybert"]["npmi"], "cramers_v_theme": sm.get("tests_theme", {}).get("cramers_v")}
    for r in al.itertuples():
        row[f"JS[{r.group}|{r.weighting}]"] = f"{r.js_distance:.3f} [{r.js_ci_low:.3f}, {r.js_ci_high:.3f}]"
    rows.append(row)

out = pd.DataFrame(rows).set_index("run").T
print(out.to_string())
out.to_csv("compare_runs.csv")
