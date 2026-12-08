import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics


def write_report(b, pred, out):
    print(metrics.classification_report(b, pred, zero_division=0))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, cm in zip(
        axes, b.columns, metrics.multilabel_confusion_matrix(b, pred)
    ):
        metrics.ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(out / "evaluation.png")

    plt.close("all")
