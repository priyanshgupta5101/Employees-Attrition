import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve
from typing import Dict, Any

def evaluate_model(y_true, y_prob, threshold: float = 0.5) -> Dict[str, Any]:
    """Evaluates the model using multiple metrics, avoiding reliance solely on accuracy."""
    y_pred = (y_prob >= threshold).astype(int)
    
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred).tolist()
    
    # Calculate costs
    # For attrition, False Negatives (missing someone who leaves) are usually costly.
    # False Positives (intervening when they wouldn't leave) have a moderate cost.
    fn = cm[1][0]
    fp = cm[0][1]
    
    metrics = {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'brier_score': float(brier),
        'false_positives': int(fp),
        'false_negatives': int(fn)
    }
    return metrics

def optimize_threshold(y_true, y_prob) -> float:
    """Finds the optimal threshold to maximize F1-score."""
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_f1 = 0
    best_thresh = 0.5
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh)
