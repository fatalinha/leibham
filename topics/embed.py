"""Step 1: chunk all letters and the AI Action Plan, embed every chunk once (GPU),
detect form-letter campaigns, and cache everything for the later steps."""
import json

import numpy as np

import data
from config import Settings


def get_encoder(s: Settings):
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(s.embed_model, device=device)
    model.max_seq_length = s.max_seq_len
    if device == "cuda":
        model.half()
    print(f"[embed] {s.embed_model} on {device}")
    return model


def run(s: Settings, force: bool = False):
    s.make_dirs()
    meta_p = s.cache_dir / "meta.json"
    if meta_p.exists() and not force and json.loads(meta_p.read_text())["key"] == s.cache_key():
        print("[embed] cache is up to date - skipping (use --force to recompute)")
        return

    letters = data.load_letters(s)
    plan = data.clean_plan(s.plan_txt.read_text(encoding="utf-8"))
    (s.cache_dir / "action_plan_clean.txt").write_text(plan, encoding="utf-8")
    chunks = data.build_chunks(letters, plan, s)
    print(f"[embed] {len(chunks)} chunks "
          f"({(chunks.source == 'plan').sum()} from the Action Plan, {len(plan.split())} plan words)")
    print(chunks[chunks.source == "corpus"].groupby("group").size().rename("chunks").to_string())

    model = get_encoder(s)
    emb = model.encode(chunks.text.tolist(), batch_size=s.embed_batch, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    # letter embedding = normalised mean of its chunk embeddings (used for near-duplicate detection)
    corp = chunks.source.values == "corpus"
    lid = chunks.letter_id.values[corp]
    letter_emb = np.zeros((len(letters), emb.shape[1]), dtype=np.float32)
    np.add.at(letter_emb, lid, emb[corp])
    letter_emb /= np.linalg.norm(letter_emb, axis=1, keepdims=True) + 1e-12
    letters["n_chunks"] = np.bincount(lid, minlength=len(letters))

    letters = data.detect_form_letters(letters, letter_emb, s)

    letters.to_parquet(s.cache_dir / "letters.parquet", index=False)
    chunks.to_parquet(s.cache_dir / "chunks.parquet", index=False)
    np.save(s.cache_dir / "emb.npy", emb)
    for f in s.cache_dir.glob("umap_*.npy"):   # projections of an old cache are stale
        f.unlink()
    meta_p.write_text(json.dumps({"key": s.cache_key(), "n_chunks": int(len(chunks)),
                                  "dim": int(emb.shape[1])}, indent=2))
    print("[embed] done")
