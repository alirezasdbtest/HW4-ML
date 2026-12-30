import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score
)


def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }


def classification_metrics(y_true, y_pred, y_probability=None):
    classes = np.unique(y_true)
    average = "binary" if len(classes) == 2 else "weighted"
    kwargs = {"average": average, "zero_division": 0}
    if average == "binary":
        kwargs["pos_label"] = classes[1]
    result = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, **kwargs)),
        "Recall": float(recall_score(y_true, y_pred, **kwargs)),
        "F1": float(f1_score(y_true, y_pred, **kwargs)),
        "Confusion Matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    if y_probability is not None and len(classes) == 2:
        try:
            result["ROC-AUC"] = float(roc_auc_score(y_true, y_probability))
        except ValueError:
            result["ROC-AUC"] = float("nan")
    return result
