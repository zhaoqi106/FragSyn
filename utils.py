import os
import math
import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_NAMES = ['ACC', 'BACC', 'Precision', 'TPR', 'AUC', 'KAPPA', 'AUPR']


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_five_fold_indices(length, seed):
    rng = random.Random(seed)
    indices = list(range(length))
    rng.shuffle(indices)

    split_indices = np.array_split(indices, 5)
    fold_indices = []

    for i in range(5):
        test_num = split_indices[i].tolist()
        train_num = []
        for j in range(5):
            if j != i:
                train_num.extend(split_indices[j].tolist())
        fold_indices.append((train_num, test_num))

    return fold_indices


def compute_metrics(y_true, y_score, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = np.asarray(y_pred).astype(int)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    tpr = recall_score(y_true, y_pred, zero_division=0)

    if len(np.unique(y_true)) < 2:
        auc = 0.0
        aupr = 0.0
    else:
        auc = roc_auc_score(y_true, y_score)
        aupr = average_precision_score(y_true, y_score)

    kappa = cohen_kappa_score(y_true, y_pred)

    return {
        'ACC': acc,
        'BACC': bacc,
        'Precision': precision,
        'TPR': tpr,
        'AUC': auc,
        'KAPPA': kappa,
        'AUPR': aupr,
    }


def format_metrics(metrics):
    return ' | '.join(['{}: {:.4f}'.format(name, metrics[name]) for name in METRIC_NAMES])


def build_metric_priority(metrics):
    return (
        float(metrics['AUC']),
        float(metrics['AUPR']),
        float(metrics['ACC']),
        float(metrics['BACC']),
        float(metrics['Precision']),
    )


def is_better_metrics(candidate_metrics, best_metrics):
    if best_metrics is None:
        return True
    return build_metric_priority(candidate_metrics) > build_metric_priority(best_metrics)


def ceil_to_n_decimals(value, n=3):
    factor = 10 ** n
    return math.ceil(float(value) * factor - 1e-12) / factor


def save_results_csv(records, result_path):
    df = pd.DataFrame(records)
    columns = ['fold', 'best_epoch'] + METRIC_NAMES
    df = df[columns].copy()

    for metric_name in METRIC_NAMES:
        df[metric_name] = df[metric_name].apply(lambda x: ceil_to_n_decimals(x, 3))

    df.to_csv(result_path, index=False)