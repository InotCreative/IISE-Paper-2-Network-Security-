"""
Unit tests for evaluation module.

Tests cover:
- Metric calculations with known inputs
- Diagnostic criteria detection
- Diagnostic report generation
"""

import pytest
import numpy as np
from attack_specialist.src.evaluation import (
    compute_metrics,
    compute_fold_metrics,
    compute_aggregate_metrics,
    detect_underfitting,
    detect_overfitting,
    detect_instability,
    generate_diagnostic_report
)


class TestMetricCalculations:
    """Test metric calculations with known inputs."""
    
    def test_compute_metrics_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 1, 0, 1])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1_score'] == 1.0
    
    def test_compute_metrics_all_wrong(self):
        """Test metrics with all wrong predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.0
        assert metrics['precision'] == 0.0
        assert metrics['recall'] == 0.0
        assert metrics['f1_score'] == 0.0
    
    def test_compute_metrics_partial_correct(self):
        """Test metrics with partially correct predictions."""
        # 3 correct out of 6: accuracy = 0.5
        # TP=1, FP=1, FN=2, TN=2
        # Precision = 1/(1+1) = 0.5
        # Recall = 1/(1+2) = 0.333...
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 0, 1])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.5
        assert abs(metrics['precision'] - 0.5) < 0.01
        assert abs(metrics['recall'] - 0.333) < 0.01
        assert abs(metrics['f1_score'] - 0.4) < 0.01
    
    def test_compute_metrics_all_negative_predictions(self):
        """Test metrics when all predictions are negative (edge case)."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.5
        assert metrics['precision'] == 0.0  # zero_division=0
        assert metrics['recall'] == 0.0
        assert metrics['f1_score'] == 0.0
    
    def test_compute_fold_metrics(self):
        """Test per-fold metric computation."""
        fold_results = [
            {
                'y_true': np.array([0, 0, 1, 1]),
                'y_pred': np.array([0, 0, 1, 1])
            },
            {
                'y_true': np.array([0, 1, 1, 0]),
                'y_pred': np.array([0, 1, 0, 0])
            }
        ]
        
        fold_metrics = compute_fold_metrics(fold_results)
        
        assert len(fold_metrics) == 2
        assert fold_metrics[0]['accuracy'] == 1.0
        assert fold_metrics[1]['accuracy'] == 0.75
    
    def test_compute_aggregate_metrics(self):
        """Test aggregate statistics across folds."""
        fold_metrics = [
            {'accuracy': 0.8, 'precision': 0.75, 'recall': 0.85, 'f1_score': 0.8},
            {'accuracy': 0.9, 'precision': 0.85, 'recall': 0.95, 'f1_score': 0.9},
            {'accuracy': 0.7, 'precision': 0.65, 'recall': 0.75, 'f1_score': 0.7}
        ]
        
        aggregate = compute_aggregate_metrics(fold_metrics)
        
        # Check mean calculations
        assert abs(aggregate['accuracy']['mean'] - 0.8) < 0.01
        assert abs(aggregate['precision']['mean'] - 0.75) < 0.01
        
        # Check std calculations
        assert aggregate['accuracy']['std'] > 0
        
        # Check min/max
        assert aggregate['accuracy']['min'] == 0.7
        assert aggregate['accuracy']['max'] == 0.9
    
    def test_compute_aggregate_metrics_single_fold(self):
        """Test aggregate metrics with single fold (edge case)."""
        fold_metrics = [
            {'accuracy': 0.85, 'precision': 0.80, 'recall': 0.90, 'f1_score': 0.85}
        ]
        
        aggregate = compute_aggregate_metrics(fold_metrics)
        
        assert aggregate['accuracy']['mean'] == 0.85
        assert aggregate['accuracy']['std'] == 0.0
        assert aggregate['accuracy']['min'] == 0.85
        assert aggregate['accuracy']['max'] == 0.85


class TestDiagnosticCriteria:
    """Test diagnostic criteria detection."""
    
    def test_detect_underfitting_below_threshold(self):
        """Test underfitting detection when accuracy is below threshold."""
        assert detect_underfitting(0.65) is True
        assert detect_underfitting(0.50) is True
        assert detect_underfitting(0.69) is True
    
    def test_detect_underfitting_above_threshold(self):
        """Test no underfitting when accuracy is above threshold."""
        assert detect_underfitting(0.70) is False
        assert detect_underfitting(0.75) is False
        assert detect_underfitting(0.90) is False
    
    def test_detect_underfitting_custom_threshold(self):
        """Test underfitting detection with custom threshold."""
        assert detect_underfitting(0.75, threshold=0.80) is True
        assert detect_underfitting(0.85, threshold=0.80) is False
    
    def test_detect_overfitting_large_gap(self):
        """Test overfitting detection with large train-CV gap."""
        assert detect_overfitting(train_accuracy=0.95, mean_cv_accuracy=0.85) is True
        assert detect_overfitting(train_accuracy=0.80, mean_cv_accuracy=0.70) is True
    
    def test_detect_overfitting_small_gap(self):
        """Test no overfitting with small train-CV gap."""
        assert detect_overfitting(train_accuracy=0.85, mean_cv_accuracy=0.82) is False
        assert detect_overfitting(train_accuracy=0.90, mean_cv_accuracy=0.88) is False
    
    def test_detect_overfitting_exact_threshold(self):
        """Test overfitting detection at exact threshold boundary."""
        # Exactly 5% gap should not trigger (> not >=)
        assert detect_overfitting(train_accuracy=0.80, mean_cv_accuracy=0.75) is False
        # Just over 5% should trigger
        assert detect_overfitting(train_accuracy=0.8001, mean_cv_accuracy=0.75) is True
    
    def test_detect_overfitting_custom_threshold(self):
        """Test overfitting detection with custom threshold."""
        assert detect_overfitting(train_accuracy=0.85, mean_cv_accuracy=0.82, threshold=0.02) is True
        assert detect_overfitting(train_accuracy=0.85, mean_cv_accuracy=0.82, threshold=0.10) is False
    
    def test_detect_instability_high_std(self):
        """Test instability detection with high standard deviation."""
        assert detect_instability(0.05) is True
        assert detect_instability(0.10) is True
        assert detect_instability(0.031) is True
    
    def test_detect_instability_low_std(self):
        """Test no instability with low standard deviation."""
        assert detect_instability(0.01) is False
        assert detect_instability(0.02) is False
        assert detect_instability(0.03) is False
    
    def test_detect_instability_custom_threshold(self):
        """Test instability detection with custom threshold."""
        assert detect_instability(0.04, threshold=0.05) is False
        assert detect_instability(0.06, threshold=0.05) is True


class TestDiagnosticReport:
    """Test diagnostic report generation."""
    
    def test_generate_diagnostic_report_no_issues(self):
        """Test report generation when no issues are detected."""
        fold_metrics = [
            {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87, 'f1_score': 0.85},
            {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.89, 'f1_score': 0.87},
            {'accuracy': 0.86, 'precision': 0.84, 'recall': 0.88, 'f1_score': 0.86}
        ]
        train_accuracy = 0.88
        
        report = generate_diagnostic_report(fold_metrics, train_accuracy)
        
        # Check structure
        assert 'aggregate_metrics' in report
        assert 'diagnostics' in report
        assert 'issues' in report
        
        # Check diagnostics
        assert report['diagnostics']['underfitting'] == False
        assert report['diagnostics']['overfitting'] == False
        assert report['diagnostics']['instability'] == False
        
        # Check issues
        assert len(report['issues']) == 1
        assert report['issues'][0]['type'] == 'none'
        assert report['issues'][0]['severity'] == 'info'
    
    def test_generate_diagnostic_report_underfitting(self):
        """Test report generation with underfitting detected."""
        fold_metrics = [
            {'accuracy': 0.65, 'precision': 0.60, 'recall': 0.70, 'f1_score': 0.65},
            {'accuracy': 0.68, 'precision': 0.63, 'recall': 0.73, 'f1_score': 0.68}
        ]
        
        report = generate_diagnostic_report(fold_metrics)
        
        assert report['diagnostics']['underfitting'] == True
        
        # Check issue description
        underfitting_issues = [i for i in report['issues'] if i['type'] == 'underfitting']
        assert len(underfitting_issues) == 1
        assert underfitting_issues[0]['severity'] == 'high'
        assert '70%' in underfitting_issues[0]['description']
    
    def test_generate_diagnostic_report_overfitting(self):
        """Test report generation with overfitting detected."""
        fold_metrics = [
            {'accuracy': 0.75, 'precision': 0.73, 'recall': 0.77, 'f1_score': 0.75},
            {'accuracy': 0.77, 'precision': 0.75, 'recall': 0.79, 'f1_score': 0.77}
        ]
        train_accuracy = 0.95
        
        report = generate_diagnostic_report(fold_metrics, train_accuracy)
        
        assert report['diagnostics']['overfitting'] == True
        
        # Check issue description
        overfitting_issues = [i for i in report['issues'] if i['type'] == 'overfitting']
        assert len(overfitting_issues) == 1
        assert overfitting_issues[0]['severity'] == 'high'
        assert 'exceeds' in overfitting_issues[0]['description']
    
    def test_generate_diagnostic_report_instability(self):
        """Test report generation with instability detected."""
        fold_metrics = [
            {'accuracy': 0.70, 'precision': 0.68, 'recall': 0.72, 'f1_score': 0.70},
            {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87, 'f1_score': 0.85},
            {'accuracy': 0.75, 'precision': 0.73, 'recall': 0.77, 'f1_score': 0.75}
        ]
        
        report = generate_diagnostic_report(fold_metrics)
        
        assert report['diagnostics']['instability'] == True
        
        # Check issue description
        instability_issues = [i for i in report['issues'] if i['type'] == 'instability']
        assert len(instability_issues) == 1
        assert instability_issues[0]['severity'] == 'medium'
        assert '0.03' in instability_issues[0]['description']
    
    def test_generate_diagnostic_report_multiple_issues(self):
        """Test report generation with multiple issues detected."""
        fold_metrics = [
            {'accuracy': 0.60, 'precision': 0.58, 'recall': 0.62, 'f1_score': 0.60},
            {'accuracy': 0.75, 'precision': 0.73, 'recall': 0.77, 'f1_score': 0.75},
            {'accuracy': 0.55, 'precision': 0.53, 'recall': 0.57, 'f1_score': 0.55}
        ]
        train_accuracy = 0.95
        
        report = generate_diagnostic_report(fold_metrics, train_accuracy)
        
        # All three issues should be detected
        assert report['diagnostics']['underfitting'] == True
        assert report['diagnostics']['overfitting'] == True
        assert report['diagnostics']['instability'] == True
        
        # Should have 3 issues
        assert len(report['issues']) == 3
        issue_types = {i['type'] for i in report['issues']}
        assert issue_types == {'underfitting', 'overfitting', 'instability'}
    
    def test_generate_diagnostic_report_without_train_accuracy(self):
        """Test report generation without train accuracy (no overfitting check)."""
        fold_metrics = [
            {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87, 'f1_score': 0.85}
        ]
        
        report = generate_diagnostic_report(fold_metrics)
        
        # Overfitting should be None (not checked)
        assert report['diagnostics']['overfitting'] is None
        
        # Should not have overfitting in issues
        issue_types = {i['type'] for i in report['issues']}
        assert 'overfitting' not in issue_types
    
    def test_generate_diagnostic_report_aggregate_metrics_structure(self):
        """Test that aggregate metrics have correct structure."""
        fold_metrics = [
            {'accuracy': 0.80, 'precision': 0.78, 'recall': 0.82, 'f1_score': 0.80},
            {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.87, 'f1_score': 0.85}
        ]
        
        report = generate_diagnostic_report(fold_metrics)
        
        # Check all metrics are present
        assert 'accuracy' in report['aggregate_metrics']
        assert 'precision' in report['aggregate_metrics']
        assert 'recall' in report['aggregate_metrics']
        assert 'f1_score' in report['aggregate_metrics']
        
        # Check each metric has required statistics
        for metric_stats in report['aggregate_metrics'].values():
            assert 'mean' in metric_stats
            assert 'std' in metric_stats
            assert 'min' in metric_stats
            assert 'max' in metric_stats


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_empty_predictions(self):
        """Test handling of empty arrays."""
        y_true = np.array([])
        y_pred = np.array([])
        
        # Should not raise an error
        metrics = compute_metrics(y_true, y_pred)
        
        # All metrics should be defined (may be nan or 0)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
    
    def test_single_class_predictions(self):
        """Test with only one class present."""
        y_true = np.array([1, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 1])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
    
    def test_boundary_threshold_values(self):
        """Test diagnostic detection at exact boundary values."""
        # Underfitting at exactly 0.70
        assert detect_underfitting(0.70) is False
        assert detect_underfitting(0.6999999) is True
        
        # Instability at exactly 0.03
        assert detect_instability(0.03) is False
        assert detect_instability(0.0300001) is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
