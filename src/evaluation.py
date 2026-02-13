"""
Evaluation module for computing metrics and diagnostics.

This module provides functions to:
- Calculate classification metrics (accuracy, precision, recall, F1-score)
- Compute per-fold and aggregate metrics
- Detect diagnostic issues (underfitting, overfitting, instability)
- Generate diagnostic reports

All metrics are computed in a leakage-safe manner using only appropriate data splits.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute classification metrics from predictions and labels.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary containing accuracy, precision, recall, and F1-score
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }


def compute_fold_metrics(fold_results: List[Dict[str, np.ndarray]]) -> List[Dict[str, float]]:
    """
    Compute metrics for each cross-validation fold.
    
    Args:
        fold_results: List of dictionaries containing 'y_true' and 'y_pred' for each fold
        
    Returns:
        List of metric dictionaries, one per fold
    """
    fold_metrics = []
    for fold_result in fold_results:
        metrics = compute_metrics(fold_result['y_true'], fold_result['y_pred'])
        fold_metrics.append(metrics)
    return fold_metrics


def compute_aggregate_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Compute aggregate statistics across folds.
    
    Args:
        fold_metrics: List of metric dictionaries from each fold
        
    Returns:
        Dictionary with mean and std for each metric
    """
    metric_names = fold_metrics[0].keys()
    aggregate = {}
    
    for metric_name in metric_names:
        values = [fold[metric_name] for fold in fold_metrics]
        aggregate[metric_name] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
    
    return aggregate


def detect_underfitting(mean_cv_accuracy: float, threshold: float = 0.70) -> bool:
    """
    Detect underfitting based on mean CV accuracy.
    
    Args:
        mean_cv_accuracy: Mean cross-validation accuracy
        threshold: Minimum acceptable accuracy (default: 70%)
        
    Returns:
        True if underfitting is detected
    """
    return mean_cv_accuracy < threshold


def detect_overfitting(train_accuracy: float, mean_cv_accuracy: float, threshold: float = 0.05) -> bool:
    """
    Detect overfitting based on train-validation gap.
    
    Args:
        train_accuracy: Accuracy on training data
        mean_cv_accuracy: Mean cross-validation accuracy
        threshold: Maximum acceptable gap (default: 5%)
        
    Returns:
        True if overfitting is detected
    """
    return train_accuracy > (mean_cv_accuracy + threshold)


def detect_instability(std_cv_accuracy: float, threshold: float = 0.03) -> bool:
    """
    Detect instability based on CV accuracy standard deviation.
    
    Args:
        std_cv_accuracy: Standard deviation of cross-validation accuracy
        threshold: Maximum acceptable standard deviation (default: 0.03)
        
    Returns:
        True if instability is detected
    """
    return std_cv_accuracy > threshold


def generate_diagnostic_report(
    fold_metrics: List[Dict[str, float]],
    train_accuracy: Optional[float] = None
) -> Dict[str, any]:
    """
    Generate comprehensive diagnostic report with flagged issues.
    
    Args:
        fold_metrics: List of metric dictionaries from each fold
        train_accuracy: Optional training accuracy for overfitting detection
        
    Returns:
        Dictionary containing:
        - aggregate_metrics: Mean and std for each metric
        - diagnostics: Flags for underfitting, overfitting, instability
        - issues: List of detected issues with descriptions
    """
    # Compute aggregate metrics
    aggregate = compute_aggregate_metrics(fold_metrics)
    
    mean_cv_accuracy = aggregate['accuracy']['mean']
    std_cv_accuracy = aggregate['accuracy']['std']
    
    # Detect diagnostic issues
    diagnostics = {
        'underfitting': detect_underfitting(mean_cv_accuracy),
        'overfitting': detect_overfitting(train_accuracy, mean_cv_accuracy) if train_accuracy is not None else None,
        'instability': detect_instability(std_cv_accuracy)
    }
    
    # Generate issue descriptions
    issues = []
    
    if diagnostics['underfitting']:
        issues.append({
            'type': 'underfitting',
            'description': f"Mean CV accuracy ({mean_cv_accuracy:.4f}) is below 70% threshold",
            'severity': 'high'
        })
    
    if diagnostics['overfitting']:
        gap = train_accuracy - mean_cv_accuracy
        issues.append({
            'type': 'overfitting',
            'description': f"Training accuracy ({train_accuracy:.4f}) exceeds CV accuracy ({mean_cv_accuracy:.4f}) by {gap:.4f} (>5%)",
            'severity': 'high'
        })
    
    if diagnostics['instability']:
        issues.append({
            'type': 'instability',
            'description': f"CV accuracy std ({std_cv_accuracy:.4f}) exceeds 0.03 threshold",
            'severity': 'medium'
        })
    
    if not issues:
        issues.append({
            'type': 'none',
            'description': 'No diagnostic issues detected',
            'severity': 'info'
        })
    
    return {
        'aggregate_metrics': aggregate,
        'diagnostics': diagnostics,
        'issues': issues
    }


def print_diagnostic_report(report: Dict[str, any]) -> None:
    """
    Print diagnostic report in a readable format.
    
    Args:
        report: Diagnostic report from generate_diagnostic_report()
    """
    print("\n" + "="*60)
    print("DIAGNOSTIC REPORT")
    print("="*60)
    
    print("\nAggregate Metrics:")
    print("-" * 60)
    for metric_name, stats in report['aggregate_metrics'].items():
        print(f"{metric_name.upper():12s}: {stats['mean']:.4f} ± {stats['std']:.4f} "
              f"(min: {stats['min']:.4f}, max: {stats['max']:.4f})")
    
    print("\nDiagnostic Checks:")
    print("-" * 60)
    for check_name, result in report['diagnostics'].items():
        if result is None:
            status = "N/A"
        elif result:
            status = "⚠ DETECTED"
        else:
            status = "✓ PASS"
        print(f"{check_name.upper():15s}: {status}")
    
    print("\nIssues:")
    print("-" * 60)
    for issue in report['issues']:
        severity_symbol = {
            'high': '🔴',
            'medium': '🟡',
            'info': '🟢'
        }.get(issue['severity'], '⚪')
        print(f"{severity_symbol} [{issue['severity'].upper()}] {issue['type'].upper()}")
        print(f"   {issue['description']}")
    
    print("="*60 + "\n")
