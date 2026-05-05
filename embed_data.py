"""
Embed four datasets and cache results to slip/embeddings/.

Datasets:
  - MS MARCO (passages + queries): topic labels via BERTopic on queries
  - Natural Questions (NQ): question-type labels via BERTopic on questions
  - BioASQ: MeSH-based specialty labels
  - CIFAR-100 (ViT): official 100 classes

Embedding models:
  - Text: BAAI/bge-base-en-v1.5 (768d)
  - Image: openai/clip-vit-base-patch32
"""

import os
import json
import numpy as np
import torch
from tqdm import tqdm

BASE = "slip"
EMB_DIR = f"{BASE}/embeddings"
LBL_DIR = f"{BASE}/labels"

N_DB_MSMARCO = 100_000
N_QUERIES_MSMARCO = 5_000

N_DB_NQ = 50_000
N_QUERIES_NQ = 3_000

N_DB_BIOASQ = 50_000
N_QUERIES_BIOASQ = 2_000

N_DB_CIFAR = 50_000  # train set
N_QUERIES_CIFAR = 5_000  # held out from test set

BATCH_SIZE_TEXT = 128  # bge-base in fp16
BATCH_SIZE_IMG = 128


# ============================================================
# TEXT EMBEDDING
# ============================================================
def get_text_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
    model = model.half()
    return model


def encode_texts(model, texts, batch_size=BATCH_SIZE_TEXT):
    """Batch-encode texts, returns L2-normalized float32 numpy array."""
    embs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return embs.astype(np.float32)


# ============================================================
# TOPIC LABELING (for MS MARCO and NQ)
# ============================================================
def cluster_topics(query_embs, n_topics_target=20, min_cluster_size=50):
    """
    Run BERTopic-style clustering on query embeddings to discover topic labels.
    We use HDBSCAN directly for control over cluster count.

    Returns:
      labels: int array, shape (M,). -1 means noise/unclustered.
    """
    import umap
    import hdbscan

    print(f"  UMAP -> 5d for clustering...")
    reducer = umap.UMAP(n_components=5, min_dist=0.0, metric="cosine", random_state=42)
    reduced = reducer.fit_transform(query_embs)

    print(f"  HDBSCAN clustering (target ~{n_topics_target} topics)...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(reduced)

    n_clusters = labels.max() + 1
    n_noise = (labels == -1).sum()
    print(f"  -> {n_clusters} clusters, {n_noise}/{len(labels)} unclustered")
    return labels


# ============================================================
# MS MARCO
# ============================================================
def embed_msmarco():
    """MS MARCO passages + dev queries."""
    out_db = f"{EMB_DIR}/msmarco_db.npy"
    out_q = f"{EMB_DIR}/msmarco_queries.npy"
    out_lbl = f"{LBL_DIR}/msmarco_labels.npy"
    if all(os.path.exists(p) for p in [out_db, out_q, out_lbl]):
        print(f"[MS MARCO] cached, skipping")
        return

    from datasets import load_dataset

    print("[MS MARCO] loading passages (subset)...")
    ds_passages = load_dataset(
        "ms_marco", "v1.1", split=f"train[:{N_DB_MSMARCO * 2}]"
    )
    # Each row has a list of passages; flatten and dedupe
    passages = []
    seen = set()
    for row in ds_passages:
        for p in row["passages"]["passage_text"]:
            if p not in seen:
                seen.add(p)
                passages.append(p)
            if len(passages) >= N_DB_MSMARCO:
                break
        if len(passages) >= N_DB_MSMARCO:
            break
    passages = passages[:N_DB_MSMARCO]
    print(f"  {len(passages)} unique passages")

    print("[MS MARCO] loading queries...")
    ds_queries = load_dataset("ms_marco", "v1.1", split=f"validation")
    queries = [row["query"] for row in ds_queries][:N_QUERIES_MSMARCO]
    print(f"  {len(queries)} queries")

    print("[MS MARCO] encoding...")
    model = get_text_encoder()
    db_emb = encode_texts(model, passages)
    q_emb = encode_texts(model, queries)
    del model
    torch.cuda.empty_cache()

    print("[MS MARCO] discovering topics...")
    labels = cluster_topics(q_emb, n_topics_target=20, min_cluster_size=50)

    np.save(out_db, db_emb)
    np.save(out_q, q_emb)
    np.save(out_lbl, labels)
    print(f"[MS MARCO] saved {db_emb.shape} {q_emb.shape}")


# ============================================================
# NATURAL QUESTIONS
# ============================================================
def embed_nq():
    out_db = f"{EMB_DIR}/nq_db.npy"
    out_q = f"{EMB_DIR}/nq_queries.npy"
    out_lbl = f"{LBL_DIR}/nq_labels.npy"
    if all(os.path.exists(p) for p in [out_db, out_q, out_lbl]):
        print(f"[NQ] cached, skipping")
        return

    from datasets import load_dataset

    print("[NQ] loading...")
    # nq_open: query+answer pairs, lighter than full NQ
    ds = load_dataset("nq_open", split="train")
    queries = [row["question"] for row in ds][:N_QUERIES_NQ]

    # For DB, use BEIR's NQ corpus (Wikipedia passages)
    ds_corpus = load_dataset("BeIR/nq", "corpus", split="corpus")
    passages = [
        f"{row['title']}. {row['text']}" for row in ds_corpus
    ][:N_DB_NQ]
    print(f"  {len(passages)} passages, {len(queries)} queries")

    print("[NQ] encoding...")
    model = get_text_encoder()
    db_emb = encode_texts(model, passages)
    q_emb = encode_texts(model, queries)
    del model
    torch.cuda.empty_cache()

    print("[NQ] discovering topics...")
    labels = cluster_topics(q_emb, n_topics_target=15, min_cluster_size=40)

    np.save(out_db, db_emb)
    np.save(out_q, q_emb)
    np.save(out_lbl, labels)
    print(f"[NQ] saved")


# ============================================================
# BIOASQ
# ============================================================
def embed_bioasq():
    """BioASQ uses MeSH terms as natural medical-specialty labels."""
    out_db = f"{EMB_DIR}/bioasq_db.npy"
    out_q = f"{EMB_DIR}/bioasq_queries.npy"
    out_lbl = f"{LBL_DIR}/bioasq_labels.npy"
    if all(os.path.exists(p) for p in [out_db, out_q, out_lbl]):
        print(f"[BioASQ] cached, skipping")
        return

    from datasets import load_dataset

    print("[BioASQ] loading...")
    # BioASQ on HF: use the question-answering subset
    ds = load_dataset("kroshan/BioASQ", split="train")

    queries = []
    query_meshes = []  # primary MeSH term per query
    for row in ds:
        q = row.get("question", "")
        meshes = row.get("snippets", [])
        if q and meshes:
            queries.append(q)
            # Use first MeSH-like tag if available; placeholder otherwise
            query_meshes.append(str(meshes[0]) if meshes else "general")
        if len(queries) >= N_QUERIES_BIOASQ:
            break

    # DB: medical abstracts. Use PubMed via HF dataset.
    print("[BioASQ] loading PubMed abstracts as DB...")
    ds_pubmed = load_dataset(
        "ccdv/pubmed-summarization", "document", split="train",
        streaming=True
    )
    passages = []
    for i, row in enumerate(ds_pubmed):
        passages.append(row["article"][:1000])  # truncate long abstracts
        if len(passages) >= N_DB_BIOASQ:
            break

    print(f"  {len(passages)} passages, {len(queries)} queries")

    print("[BioASQ] encoding...")
    model = get_text_encoder()
    db_emb = encode_texts(model, passages)
    q_emb = encode_texts(model, queries)
    del model
    torch.cuda.empty_cache()

    # If MeSH labels are sparse/missing, fall back to clustering
    if len(set(query_meshes)) < 5:
        print("[BioASQ] MeSH labels sparse, clustering instead...")
        labels = cluster_topics(q_emb, n_topics_target=10, min_cluster_size=30)
    else:
        # Map distinct MeSH strings to integers, keep top-K most frequent
        from collections import Counter
        cnt = Counter(query_meshes)
        top_k = [m for m, _ in cnt.most_common(10)]
        m2i = {m: i for i, m in enumerate(top_k)}
        labels = np.array([m2i.get(m, -1) for m in query_meshes])

    np.save(out_db, db_emb)
    np.save(out_q, q_emb)
    np.save(out_lbl, labels)
    print(f"[BioASQ] saved")


# ============================================================
# CIFAR-100 with CLIP ViT
# ============================================================
def embed_cifar100():
    out_db = f"{EMB_DIR}/cifar100_db.npy"
    out_q = f"{EMB_DIR}/cifar100_queries.npy"
    out_lbl_db = f"{LBL_DIR}/cifar100_db_labels.npy"
    out_lbl_q = f"{LBL_DIR}/cifar100_query_labels.npy"
    if all(os.path.exists(p) for p in [out_db, out_q, out_lbl_db, out_lbl_q]):
        print(f"[CIFAR-100] cached, skipping")
        return

    from torchvision import datasets, transforms
    from transformers import CLIPProcessor, CLIPModel

    print("[CIFAR-100] loading...")
    train = datasets.CIFAR100(root="/tmp/cifar", train=True, download=True)
    test = datasets.CIFAR100(root="/tmp/cifar", train=False, download=True)

    print("[CIFAR-100] loading CLIP...")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().half().eval()

    def encode_images(images, batch_size=BATCH_SIZE_IMG):
        embs = []
        for i in tqdm(range(0, len(images), batch_size)):
            batch = images[i : i + batch_size]
            inputs = processor(images=batch, return_tensors="pt").to("cuda")
            inputs = {k: v.half() for k, v in inputs.items()}
            with torch.no_grad():
                feat = model.get_image_features(**inputs)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = feat / feat.norm(dim=-1, keepdim=True)
            embs.append(feat.float().cpu().numpy())
        return np.concatenate(embs, axis=0)

    db_imgs = [train[i][0] for i in range(N_DB_CIFAR)]
    db_labels = np.array([train[i][1] for i in range(N_DB_CIFAR)])
    q_imgs = [test[i][0] for i in range(N_QUERIES_CIFAR)]
    q_labels = np.array([test[i][1] for i in range(N_QUERIES_CIFAR)])

    print("[CIFAR-100] encoding DB...")
    db_emb = encode_images(db_imgs)
    print("[CIFAR-100] encoding queries...")
    q_emb = encode_images(q_imgs)

    del model, processor
    torch.cuda.empty_cache()

    np.save(out_db, db_emb)
    np.save(out_q, q_emb)
    np.save(out_lbl_db, db_labels)
    np.save(out_lbl_q, q_labels)
    print(f"[CIFAR-100] saved")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    os.makedirs(EMB_DIR, exist_ok=True)
    os.makedirs(LBL_DIR, exist_ok=True)

    embed_cifar100()
    embed_msmarco()
    embed_nq()
    embed_bioasq()

    print("\n[ALL DONE] Embeddings cached at", EMB_DIR)
