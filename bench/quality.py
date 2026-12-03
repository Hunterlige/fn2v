"""Embedding quality: node classification (labels.npz) or link prediction (linkpred.npz)."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier

DATA = Path(__file__).resolve().parent / "data"
PRIMARY_METRIC = {"classification": "micro_f1", "linkpred": "auc"}


def load_embeddings(path):
    z = np.load(path)
    return {name: i for i, name in enumerate(z["names"].tolist())}, z["vectors"]


def lookup(index, vectors, nodes):
    out = np.zeros((len(nodes), vectors.shape[1]), dtype=np.float32)
    missing = 0
    for row, node in enumerate(nodes):
        i = index.get(str(node))
        if i is None:
            missing += 1
        else:
            out[row] = vectors[i]
    return out, missing


# DeepWalk/node2vec protocol: one-vs-rest logistic regression on 50% of nodes, predict the top-k labels.
def classification(index, vectors, labels_npz, seed=0):
    z = np.load(labels_npz)
    x, missing = lookup(index, vectors, z["nodes"])
    y = z["labels"]
    perm = np.random.default_rng(seed).permutation(len(y))
    tr, te = perm[: len(y) // 2], perm[len(y) // 2 :]
    clf = OneVsRestClassifier(LogisticRegression(max_iter=1000), n_jobs=-1).fit(
        x[tr], y[tr]
    )
    scores = clf.predict_proba(x[te])
    pred = np.zeros_like(y[te])
    for row, k in enumerate(y[te].sum(axis=1)):
        pred[row, np.argsort(-scores[row])[:k]] = 1
    return {
        "task": "classification",
        "micro_f1": float(f1_score(y[te], pred, average="micro")),
        "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
        "missing_nodes": missing,
    }


# Cosine similarity of endpoints, ROC-AUC of held-out edges against sampled non-edges.
def linkpred(index, vectors, linkpred_npz):
    z = np.load(linkpred_npz)
    pairs = np.concatenate([z["pos"], z["neg"]])
    a, ma = lookup(index, vectors, pairs[:, 0])
    b, mb = lookup(index, vectors, pairs[:, 1])
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    score = (a * b).sum(axis=1) / np.maximum(na * nb, 1e-12)
    truth = np.r_[np.ones(len(z["pos"])), np.zeros(len(z["neg"]))]
    return {
        "task": "linkpred",
        "auc": float(roc_auc_score(truth, score)),
        "missing_nodes": ma + mb,
    }


def has_task(dataset):
    return any((DATA / dataset / f).exists() for f in ("labels.npz", "linkpred.npz"))


def evaluate(emb_path, dataset):
    index, vectors = load_embeddings(emb_path)
    if (DATA / dataset / "labels.npz").exists():
        return classification(index, vectors, DATA / dataset / "labels.npz")
    return linkpred(index, vectors, DATA / dataset / "linkpred.npz")


def primary_value(result):
    return result[PRIMARY_METRIC[result["task"]]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("embeddings")
    ap.add_argument("dataset")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.embeddings, args.dataset), indent=2))
