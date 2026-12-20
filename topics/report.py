"""Small output helpers: LaTeX tables (booktabs, no jinja2 dependency) and topic labels."""
from pathlib import Path

import pandas as pd


def _esc(x) -> str:
    s = str(x)
    if s.startswith("$") and s.endswith("$"):
        return s
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s


def df_to_tex(df: pd.DataFrame, path: Path, caption: str = "", label: str = "", floatfmt: str = "%.3f"):
    cols = list(df.columns)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(_esc(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("--" if pd.isna(v) else floatfmt % v)
            else:
                cells.append(_esc(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_labels(results_dir: Path, model: str, kind: str, auto: dict) -> dict:
    """Manual labels override automatic ones.

    kind = 'topic' or 'theme'. The file results/<kind>_labels_<model>.csv
    (columns: id,label) is written as a template by fit.py; edit the 'label'
    column and re-run the analyze step."""
    p = Path(results_dir) / f"{kind}_labels_{model}.csv"
    labels = dict(auto)
    if p.exists():
        df = pd.read_csv(p, keep_default_na=False)
        for i, lab in zip(df["id"], df["label"]):
            if str(lab).strip():
                labels[int(i)] = str(lab).strip()
    return labels
