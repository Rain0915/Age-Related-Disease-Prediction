"""Leakage-aware out-of-fold comparison on ICR train.csv."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, balanced_accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay, log_loss)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from torch import nn


def load_data(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No training rows")
    features = sorted(set(rows[0]) - {"Class", "Id", "EJ"})
    if len({r["Id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    x = [[float(r[k] or "nan") for k in features] + [{"A": 0, "B": 1}[r["EJ"]]]
         for r in rows]
    return np.array(x), np.array([int(r["Class"]) for r in rows]), features + ["EJ"]


def neural_net(x, y, test, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(.3),
                          nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    criterion = nn.BCEWithLogitsLoss()
    inputs, labels = torch.Tensor(x), torch.Tensor(y)
    for _ in range(30):
        for ix in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            loss = criterion(model(inputs[ix]).flatten(), labels[ix])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(torch.Tensor(test)).flatten().sigmoid().numpy()


def main():
    x, y, names = load_data(Path("data/train.csv"))
    out = Path("results")
    out.mkdir(exist_ok=True)
    scores = {k: np.full(len(y), np.nan) for k in ["Logistic", "Boosting", "MLP"]}
    importance = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (train, test) in enumerate(folds.split(x, y)):
        prep = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
        a, b = prep.fit_transform(x[train]), prep.transform(x[test])
        lr = LogisticRegression(max_iter=3000).fit(a, y[train])
        gb = GradientBoostingClassifier(random_state=42, learning_rate=.05).fit(a, y[train])
        importance.append(gb.feature_importances_)
        scores["Logistic"][test] = lr.predict_proba(b)[:, 1]
        scores["Boosting"][test] = gb.predict_proba(b)[:, 1]
        scores["MLP"][test] = neural_net(a, y[train], b, 42 + k)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="gray")
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "roc_auc", "balanced_accuracy", "log_loss"])
        for panel, (name, prob) in zip(axes.flat[1:], scores.items()):
            assert np.isfinite(prob).all()
            auc = roc_auc_score(y, prob)
            pred = prob >= .5
            row = [name, round(auc, 4), round(balanced_accuracy_score(y, pred), 4),
                   round(log_loss(y, prob), 4)]
            print(row)
            writer.writerow(row)
            ax.plot(*roc_curve(y, prob)[:2], label=f"{name}  {auc:.3f}")
            ConfusionMatrixDisplay(confusion_matrix(y, pred)).plot(
                ax=panel, colorbar=False, cmap="Blues")
            panel.set_title(name)
    ax.set(title="Out-of-fold ROC", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.savefig(out / "comparison.png", dpi=150)
    avg = np.mean(importance, axis=0)
    top = np.argsort(avg)[-12:]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.barh(np.array(names)[top], avg[top], color="#147a80")
    ax.set_title("Gradient boosting | Mean impurity importance")
    fig.savefig(out / "importance.png", dpi=150)


if __name__ == "__main__":
    main()
