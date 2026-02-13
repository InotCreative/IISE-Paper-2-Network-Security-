"""
Simple wrapper script to run attack specialist training experiments.

This script runs experiments for all attack types automatically.
"""

import sys
import argparse
from pathlib import Path


ATTACK_TYPES = ['Fuzzers', 'Analysis', 'Backdoor', 'DoS', 'Exploits', 
                'Generic', 'Reconnaissance', 'Shellcode', 'Worms']


def prompt_for_inputs():
    """Interactively prompt user for experiment parameters."""
    print("\n" + "="*60)
    print("ATTACK SPECIALIST DETECTION - EXPERIMENT SETUP")
    print("="*60)
    
    # Training data path
    while True:
        train_path = input("\nEnter path to training CSV file: ").strip()
        if Path(train_path).exists():
            break
        print(f"File not found: {train_path}")
    
    # Test data path
    while True:
        test_path = input("Enter path to test CSV file: ").strip()
        if Path(test_path).exists():
            break
        print(f"File not found: {test_path}")
    
    # Output directory
    output_dir = input("\nEnter output directory (default: results): ").strip()
    if not output_dir:
        output_dir = "results"
    
    # Random seed
    random_state = input("Enter random seed (default: 42): ").strip()
    if not random_state:
        random_state = "42"
    
    # Number of CV folds
    n_splits = input("Enter number of CV folds (default: 5): ").strip()
    if not n_splits:
        n_splits = "5"
    
    return {
        'train_path': train_path,
        'test_path': test_path,
        'output_dir': output_dir,
        'random_state': random_state,
        'n_splits': n_splits
    }


def run_training(attack_type, params):
    """Run the training script for a single attack type."""
    import subprocess
    
    cmd = [
        sys.executable, 'main.py',
        '--attack-type', attack_type,
        '--train-path', params['train_path'],
        '--test-path', params['test_path'],
        '--output-dir', params['output_dir'],
        '--random-state', params['random_state'],
        '--n-splits', params['n_splits']
    ]
    
    print("\n" + "="*60)
    print(f"TRAINING: {attack_type}")
    print("="*60)
    
    result = subprocess.run(cmd)
    return result.returncode


def run_evaluation(attack_type, params):
    """Run evaluation for a single attack type."""
    import subprocess
    
    cmd = [
        sys.executable, 'evaluate.py',
        '--attack-type', attack_type,
        '--output-dir', params['output_dir'],
        '--train-path', params['train_path'],
        '--test-path', params['test_path']
    ]
    
    print("\n" + "="*60)
    print(f"EVALUATING: {attack_type}")
    print("="*60)
    
    result = subprocess.run(cmd)
    return result.returncode


def main():
    """Main entry point - runs all attack types."""
    parser = argparse.ArgumentParser(
        description='Run attack specialist detection for all attack types',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script trains and evaluates specialists for all 9 attack types.

Examples:
  # Full pipeline (training + evaluation)
  python run_experiment.py --train-path data/train.csv --test-path data/test.csv

  # Training only (skip evaluation)
  python run_experiment.py --train-path data/train.csv --test-path data/test.csv --train-only
        """
    )
    
    parser.add_argument('--train-path', type=str, help='Path to training CSV')
    parser.add_argument('--test-path', type=str, help='Path to test CSV')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    parser.add_argument('--random-state', type=str, default='42', help='Random seed')
    parser.add_argument('--n-splits', type=str, default='5', help='Number of CV folds')
    parser.add_argument('--train-only', action='store_true', help='Skip test evaluation')
    
    args = parser.parse_args()
    
    # If no arguments provided, use interactive mode
    if not args.train_path or not args.test_path:
        params = prompt_for_inputs()
    else:
        params = {
            'train_path': args.train_path,
            'test_path': args.test_path,
            'output_dir': args.output_dir,
            'random_state': args.random_state,
            'n_splits': args.n_splits
        }
    
    print("\n" + "="*60)
    print("RUNNING ALL ATTACK SPECIALISTS")
    print("="*60)
    print(f"Attack types: {', '.join(ATTACK_TYPES)}")
    print(f"Training data: {params['train_path']}")
    print(f"Test data: {params['test_path']}")
    print(f"Output: {params['output_dir']}")
    print("="*60)
    
    results = {}
    
    # Train all attack types
    for attack_type in ATTACK_TYPES:
        return_code = run_training(attack_type, params)
        results[attack_type] = {'training': return_code}
        
        if return_code != 0:
            print(f"\n⚠️  Training failed for {attack_type}")
            results[attack_type]['evaluation'] = None
            continue
    
    # Run evaluation for all (unless skipped)
    if not args.train_only:
        print("\n" + "="*60)
        print("STARTING TEST EVALUATION FOR ALL ATTACK TYPES")
        print("="*60)
        
        for attack_type in ATTACK_TYPES:
            if results[attack_type]['training'] == 0:
                return_code = run_evaluation(attack_type, params)
                results[attack_type]['evaluation'] = return_code
            else:
                results[attack_type]['evaluation'] = None
    
    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    for attack_type in ATTACK_TYPES:
        train_status = "✓" if results[attack_type]['training'] == 0 else "✗"
        eval_status = ""
        if 'evaluation' in results[attack_type]:
            if results[attack_type]['evaluation'] is None:
                eval_status = " | Eval: Skipped"
            elif results[attack_type]['evaluation'] == 0:
                eval_status = " | Eval: ✓"
            else:
                eval_status = " | Eval: ✗"
        print(f"{attack_type:15s}: Train {train_status}{eval_status}")
    
    print("="*60)
    print(f"\nResults saved to: {params['output_dir']}/")
    print("="*60 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
