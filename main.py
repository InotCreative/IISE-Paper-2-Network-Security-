"""
Main training script for attack specialist detection.

This script orchestrates the complete training pipeline:
1. Load and filter data for binary classification
2. Train stacked ensemble with cross-validation
3. Save trained models, OOF predictions, and CV results
4. Generate training report with metrics and diagnostics
"""

import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import warnings
from sklearn.exceptions import ConvergenceWarning

# Suppress sklearn warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)

from src.data_loader import DataLoader, filter_for_binary_classification, ATTACK_CATEGORIES
from src.ensemble import StackedEnsemble
from src.evaluation import generate_diagnostic_report, print_diagnostic_report
from src.optimal_features import determine_optimal_features


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Train attack specialist detection model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available attack types:
  {', '.join(ATTACK_CATEGORIES)}

Example usage:
  python main.py --attack-type DoS --train-path data/train.csv --test-path data/test.csv
  python main.py --attack-type Fuzzers --output-dir results/fuzzers
        """
    )
    
    parser.add_argument(
        '--attack-type',
        type=str,
        required=True,
        choices=ATTACK_CATEGORIES,
        help='Attack type to train specialist for'
    )
    
    parser.add_argument(
        '--train-path',
        type=str,
        required=True,
        help='Path to training CSV file'
    )
    
    parser.add_argument(
        '--test-path',
        type=str,
        required=True,
        help='Path to test CSV file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Directory to save results (default: results)'
    )
    
    parser.add_argument(
        '--n-splits',
        type=int,
        default=5,
        help='Number of cross-validation folds (default: 5)'
    )
    
    parser.add_argument(
        '--n-features',
        type=int,
        default=None,
        help='Number of features to select per fold (default: auto-determine optimal)'
    )
    
    parser.add_argument(
        '--feature-candidates',
        type=int,
        nargs='+',
        default=None,
        help='Feature count candidates for grid search (default: 6, 10, 14, ..., 50)'
    )
    
    parser.add_argument(
        '--smote-threshold',
        type=float,
        default=20.0,
        help='Imbalance ratio threshold for SMOTE (default: 20.0)'
    )
    
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=['xgboost', 'extra_trees', 'random_forest', 'catboost', 'gradient_boosting'],
        choices=['xgboost', 'extra_trees', 'random_forest', 'catboost', 'gradient_boosting'],
        help='Base models to use in ensemble (default: all)'
    )
    
    parser.add_argument(
        '--label-column',
        type=str,
        default='attack_cat',
        help='Name of label column in dataset (default: attack_cat)'
    )
    
    return parser.parse_args()


def setup_output_directory(output_dir: str, attack_type: str) -> Path:
    """
    Create output directory structure for results.
    
    Args:
        output_dir: Base output directory
        attack_type: Attack type being trained
        
    Returns:
        Path to attack-specific output directory
    """
    base_dir = Path(output_dir)
    attack_dir = base_dir / attack_type.lower()
    
    # Create subdirectories
    (attack_dir / 'models').mkdir(parents=True, exist_ok=True)
    (attack_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    (attack_dir / 'reports').mkdir(parents=True, exist_ok=True)
    
    return attack_dir


def save_training_artifacts(
    output_dir: Path,
    ensemble: StackedEnsemble,
    oof_predictions: np.ndarray,
    cv_results: dict,
    attack_type: str
):
    """
    Save trained models, OOF predictions, and CV results.
    
    Args:
        output_dir: Output directory path
        ensemble: Trained stacked ensemble
        oof_predictions: Out-of-fold predictions
        cv_results: Cross-validation results
        attack_type: Attack type
    """
    print("\n" + "="*60)
    print("Saving Training Artifacts")
    print("="*60)
    
    # Save ensemble model
    ensemble_path = output_dir / 'models' / 'ensemble.pkl'
    with open(ensemble_path, 'wb') as f:
        pickle.dump(ensemble, f)
    print(f"Saved ensemble model: {ensemble_path}")
    
    # Save OOF predictions
    oof_path = output_dir / 'predictions' / 'oof_predictions.npy'
    np.save(oof_path, oof_predictions)
    print(f"Saved OOF predictions: {oof_path}")
    
    # Save CV results as JSON (convert numpy types to native Python types)
    cv_results_serializable = {}
    for model_name, results in cv_results.items():
        cv_results_serializable[model_name] = {
            'mean_metrics': {k: float(v) for k, v in results['mean_metrics'].items()},
            'std_metrics': {k: float(v) for k, v in results['std_metrics'].items()},
            'fold_count': len(results['fold_metrics'])
        }
    
    cv_results_path = output_dir / 'reports' / 'cv_results.json'
    with open(cv_results_path, 'w') as f:
        json.dump(cv_results_serializable, f, indent=2)
    print(f"Saved CV results: {cv_results_path}")
    
    print("="*60 + "\n")


def generate_training_report(
    output_dir: Path,
    attack_type: str,
    cv_results: dict,
    ensemble: StackedEnsemble,
    args: argparse.Namespace
):
    """
    Generate comprehensive training report with metrics and diagnostics.
    
    Args:
        output_dir: Output directory path
        attack_type: Attack type
        cv_results: Cross-validation results
        ensemble: Trained ensemble
        args: Command-line arguments
    """
    print("\n" + "="*60)
    print("Generating Training Report")
    print("="*60)
    
    report = {
        'attack_type': attack_type,
        'timestamp': datetime.now().isoformat(),
        'configuration': {
            'n_splits': args.n_splits,
            'n_features': args.n_features,
            'smote_threshold': args.smote_threshold,
            'random_state': args.random_state,
            'base_models': args.models
        },
        'base_model_results': {},
        'ensemble_results': {},
        'diagnostics': {}
    }
    
    # Add base model results
    for model_name, results in cv_results.items():
        report['base_model_results'][model_name] = {
            'mean_accuracy': float(results['mean_metrics']['accuracy']),
            'std_accuracy': float(results['std_metrics']['accuracy']),
            'mean_f1': float(results['mean_metrics']['f1']),
            'std_f1': float(results['std_metrics']['f1']),
            'mean_precision': float(results['mean_metrics']['precision']),
            'mean_recall': float(results['mean_metrics']['recall'])
        }
    
    # Get OOF matrix for ensemble evaluation
    oof_matrix = ensemble.get_oof_matrix()
    
    # Calculate ensemble OOF performance
    # Note: We need the true labels, which we'll get from the first model's CV results
    # This is a simplification - in practice, we'd pass y_train to this function
    
    # Add meta-learner coefficients
    meta_coef = ensemble.get_meta_learner_coefficients()
    if meta_coef is not None:
        report['ensemble_results']['meta_learner_coefficients'] = {
            model_name: float(coef)
            for model_name, coef in zip(args.models, meta_coef[0])
        }
    
    # Generate diagnostics for each base model
    for model_name, results in cv_results.items():
        # Create fold metrics list for diagnostic report
        fold_metrics = []
        for fold_idx, fold_info in results['fold_metrics'].items():
            fold_metrics.append({
                'accuracy': fold_info['val_accuracy'],
                'precision': fold_info['val_precision'],
                'recall': fold_info['val_recall'],
                'f1_score': fold_info['val_f1']
            })
        
        # Generate diagnostic report
        diagnostic = generate_diagnostic_report(fold_metrics)
        
        report['diagnostics'][model_name] = {
            'underfitting': bool(diagnostic['diagnostics']['underfitting']),
            'instability': bool(diagnostic['diagnostics']['instability']),
            'issues': [
                {
                    'type': issue['type'],
                    'description': issue['description'],
                    'severity': issue['severity']
                }
                for issue in diagnostic['issues']
            ]
        }
    
    # Save report
    report_path = output_dir / 'reports' / 'training_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved training report: {report_path}")
    
    # Print summary
    print("\n" + "="*60)
    print(f"TRAINING SUMMARY - {attack_type}")
    print("="*60)
    print("\nBase Model Performance (Cross-Validation):")
    print("-" * 60)
    for model_name, metrics in report['base_model_results'].items():
        print(f"{model_name:20s}: Accuracy={metrics['mean_accuracy']:.4f} (±{metrics['std_accuracy']:.4f}), "
              f"F1={metrics['mean_f1']:.4f} (±{metrics['std_f1']:.4f})")
    
    if 'meta_learner_coefficients' in report['ensemble_results']:
        print("\nMeta-Learner Coefficients:")
        print("-" * 60)
        for model_name, coef in report['ensemble_results']['meta_learner_coefficients'].items():
            print(f"{model_name:20s}: {coef:.4f}")
    
    print("\nDiagnostic Summary:")
    print("-" * 60)
    for model_name, diag in report['diagnostics'].items():
        issues = [issue for issue in diag['issues'] if issue['type'] != 'none']
        if issues:
            print(f"{model_name:20s}: {len(issues)} issue(s) detected")
            for issue in issues:
                print(f"  - [{issue['severity'].upper()}] {issue['type']}: {issue['description']}")
        else:
            print(f"{model_name:20s}: No issues detected")
    
    print("="*60 + "\n")


def main():
    """Main training pipeline."""
    args = parse_arguments()
    
    print("\n" + "="*60)
    print("ATTACK SPECIALIST DETECTION - TRAINING")
    print("="*60)
    print(f"Attack Type: {args.attack_type}")
    print(f"Training Data: {args.train_path}")
    print(f"Test Data: {args.test_path}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Base Models: {', '.join(args.models)}")
    print(f"CV Folds: {args.n_splits}")
    if args.n_features:
        print(f"Features per Fold: {args.n_features} (fixed)")
    else:
        print(f"Features per Fold: Auto-determine optimal")
    print(f"Random State: {args.random_state}")
    print("="*60 + "\n")
    
    # Setup output directory
    output_dir = setup_output_directory(args.output_dir, args.attack_type)
    print(f"Results will be saved to: {output_dir}\n")
    
    # Load data
    print("="*60)
    print("Loading Data")
    print("="*60)
    data_loader = DataLoader(args.train_path, args.test_path)
    train_data = data_loader.load_train_data()
    print(f"Training data shape: {train_data.shape}")
    
    # Filter for binary classification
    print(f"\nFiltering for binary classification: {args.attack_type} vs Normal")
    X_train, y_train = filter_for_binary_classification(
        train_data,
        args.attack_type,
        label_column=args.label_column
    )
    
    # Reset indices to ensure contiguous indexing for cross-validation
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    
    print(f"Filtered training data shape: {X_train.shape}")
    print("="*60 + "\n")
    
    # Identify categorical columns (if any)
    # For UNSW-NB15, these columns contain string values
    # Auto-detect categorical columns based on dtype
    categorical_columns = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Also remove columns that shouldn't be used as features
    # (like 'id', 'label' if present)
    columns_to_drop = ['id', 'label'] 
    for col in columns_to_drop:
        if col in X_train.columns:
            X_train = X_train.drop(columns=[col])
            categorical_columns = [c for c in categorical_columns if c != col]
    
    print(f"Detected categorical columns: {categorical_columns}")
    
    # Determine optimal feature count if not specified
    if args.n_features is None:
        optimal_k, search_results = determine_optimal_features(
            X_train,
            y_train,
            feature_candidates=args.feature_candidates,
            random_state=args.random_state,
            categorical_columns=categorical_columns
        )
        n_features = optimal_k
        
        # Save search results
        search_results_path = output_dir / 'reports' / 'feature_search_results.json'
        search_results_serializable = {
            str(k): {'val_accuracy': float(v['val_accuracy'])}
            for k, v in search_results.items()
        }
        with open(search_results_path, 'w') as f:
            json.dump({
                'optimal_k': optimal_k,
                'search_results': search_results_serializable
            }, f, indent=2)
        print(f"Feature search results saved to: {search_results_path}\n")
    else:
        n_features = args.n_features
        print(f"Using specified feature count: {n_features}\n")
    
    # Train stacked ensemble
    ensemble = StackedEnsemble(
        model_names=args.models,
        n_splits=args.n_splits,
        n_features=n_features,
        smote_threshold=args.smote_threshold,
        random_state=args.random_state,
        categorical_columns=categorical_columns
    )
    
    ensemble.fit(X_train, y_train)
    
    # Get results
    cv_results = ensemble.get_cv_results()
    oof_predictions = ensemble.get_oof_matrix()
    
    # Save artifacts
    save_training_artifacts(
        output_dir,
        ensemble,
        oof_predictions,
        cv_results,
        args.attack_type
    )
    
    # Generate report
    generate_training_report(
        output_dir,
        args.attack_type,
        cv_results,
        ensemble,
        args
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"All results saved to: {output_dir}")
    print(f"\nTo evaluate on test set, run:")
    print(f"  python evaluate.py --attack-type {args.attack_type} --output-dir {args.output_dir}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
