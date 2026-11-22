from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
out = Path("output")
out.mkdir(exist_ok=True)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from dataset import load
from catboost import CatBoostClassifier as Model
from sklearn.multioutput import MultiOutputClassifier

x, y = load(*sys.argv[1:])
x.describe(include="all").to_csv(out / "summary.csv")
train, test, a, b = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
)
numbers = x.select_dtypes(include="number").columns.tolist()
categories = x.columns.difference(numbers).tolist()
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
)
model = make_pipeline(
    prep,
    MultiOutputClassifier(
        Model(
            iterations=35,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=42,
        )
    ),
)
model.fit(train, a)
pred = model.predict(test)
print(metrics.classification_report(b, pred, zero_division=0))
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, col, cm in zip(axes, b.columns, metrics.multilabel_confusion_matrix(b, pred)):
    metrics.ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(out / "evaluation.png")
