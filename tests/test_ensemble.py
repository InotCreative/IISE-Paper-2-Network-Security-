"""
Unit tests for ensemble construction.

Tests cover:
- OOF matrix concatenation
- Meta-learner training on OOF predictions
- Retrained models using consistent preprocessing
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from attack_specialist.src.ensemble import (
    OOFMatrixBuilder,
    MetaLearner,
    FullTrainingSetRetrainer
)


class TestOOFMatrixBuilder:
    """Test OOF matrix concatenation."""
    
    def test_add_single_model_predictions(self):
        """Test adding predictions from a single model."""
        builder = OOFMatrixBuilder()
        
        # Create sample OOF predictions
        oof_preds = np.array([0.1, 0.3, 0.7, 0.9, 0.2])
        
        builder.add_model_predictions("model1", oof_preds)
        
        # Check matrix shape
        matrix = builder.get_oof_matrix()
        assert matrix.shape == (5, 1)
        assert np.allclose(matrix[:, 0], oof_preds)
        
        # Check model names
        assert builder.get_model_names() == ["model1"]
    
    def test_add_multiple_model_predictions(self):
        """Test adding predictions from multiple models."""
        builder = OOFMatrixBuilder()
        
        # Create sample OOF predictions from 3 models
        oof_preds1 = np.array([0.1, 0.3, 0.7, 0.9, 0.2])
        oof_preds2 = np.array([0.2, 0.4, 0.6, 0.8, 0.3])
        oof_preds3 = np.array([0.15, 0.35, 0.65, 0.85, 0.25])
        
        builder.add_model_predictions("xgboost", oof_preds1)
        builder.add_model_predictions("random_forest", oof_preds2)
        builder.add_model_predictions("extra_trees", oof_preds3)
        
        # Check matrix shape
        matrix = builder.get_oof_matrix()
        assert matrix.shape == (5, 3)
        
        # Check each column
        assert np.allclose(matrix[:, 0], oof_preds1)
        assert np.allclose(matrix[:, 1], oof_preds2)
        assert np.allclose(matrix[:, 2], oof_preds3)
        
        # Check model names order
        assert builder.get_model_names() == ["xgboost", "random_forest", "extra_trees"]
    
    def test_inconsistent_prediction_length_raises_error(self):
        """Test that inconsistent prediction lengths raise an error."""
        builder = OOFMatrixBuilder()
        
        # Add first model with 5 samples
        oof_preds1 = np.array([0.1, 0.3, 0.7, 0.9, 0.2])
        builder.add_model_predictions("model1", oof_preds1)
        
        # Try to add second model with 4 samples
        oof_preds2 = np.array([0.2, 0.4, 0.6, 0.8])
        
        with pytest.raises(ValueError, match="Inconsistent prediction length"):
            builder.add_model_predictions("model2", oof_preds2)
    
    def test_multidimensional_predictions_raise_error(self):
        """Test that multidimensional predictions raise an error."""
        builder = OOFMatrixBuilder()
        
        # Create 2D predictions
        oof_preds = np.array([[0.1, 0.9], [0.3, 0.7], [0.7, 0.3]])
        
        with pytest.raises(ValueError, match="OOF predictions must be 1D"):
            builder.add_model_predictions("model1", oof_preds)
    
    def test_get_oof_matrix_before_adding_raises_error(self):
        """Test that getting matrix before adding predictions raises an error."""
        builder = OOFMatrixBuilder()
        
        with pytest.raises(ValueError, match="No OOF predictions have been added"):
            builder.get_oof_matrix()
    
    def test_get_model_names_returns_copy(self):
        """Test that get_model_names returns a copy, not reference."""
        builder = OOFMatrixBuilder()
        
        oof_preds = np.array([0.1, 0.3, 0.7])
        builder.add_model_predictions("model1", oof_preds)
        
        names1 = builder.get_model_names()
        names2 = builder.get_model_names()
        
        # Modify first list
        names1.append("model2")
        
        # Second list should be unchanged
        assert len(names2) == 1
        assert names2 == ["model1"]


class TestMetaLearner:
    """Test meta-learner training on OOF predictions."""
    
    def test_meta_learner_initialization(self):
        """Test meta-learner initialization."""
        meta = MetaLearner(random_state=42, max_iter=500)
        
        assert meta.random_state == 42
        assert meta.max_iter == 500
        assert not meta.is_fitted
        assert meta.model is None
    
    def test_meta_learner_fit(self):
        """Test meta-learner fitting on OOF matrix."""
        # Create synthetic OOF matrix (100 samples, 3 models)
        np.random.seed(42)
        oof_matrix = np.random.rand(100, 3)
        y_true = np.random.randint(0, 2, 100)
        
        meta = MetaLearner(random_state=42)
        meta.fit(oof_matrix, y_true)
        
        assert meta.is_fitted
        assert meta.model is not None
        assert meta.get_coefficients() is not None
        assert meta.get_coefficients().shape == (1, 3)
    
    def test_meta_learner_predict(self):
        """Test meta-learner predictions."""
        # Create synthetic data
        np.random.seed(42)
        oof_matrix = np.random.rand(100, 3)
        y_true = np.random.randint(0, 2, 100)
        
        # Train meta-learner
        meta = MetaLearner(random_state=42)
        meta.fit(oof_matrix, y_true)
        
        # Make predictions
        test_matrix = np.random.rand(20, 3)
        predictions = meta.predict(test_matrix)
        
        assert predictions.shape == (20,)
        assert np.all((predictions == 0) | (predictions == 1))
    
    def test_meta_learner_predict_proba(self):
        """Test meta-learner probability predictions."""
        # Create synthetic data
        np.random.seed(42)
        oof_matrix = np.random.rand(100, 3)
        y_true = np.random.randint(0, 2, 100)
        
        # Train meta-learner
        meta = MetaLearner(random_state=42)
        meta.fit(oof_matrix, y_true)
        
        # Make probability predictions
        test_matrix = np.random.rand(20, 3)
        proba = meta.predict_proba(test_matrix)
        
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert np.all((proba >= 0) & (proba <= 1))
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises an error."""
        meta = MetaLearner(random_state=42)
        test_matrix = np.random.rand(20, 3)
        
        with pytest.raises(ValueError, match="Meta-learner must be fitted before predict"):
            meta.predict(test_matrix)
    
    def test_predict_proba_before_fit_raises_error(self):
        """Test that predict_proba before fitting raises an error."""
        meta = MetaLearner(random_state=42)
        test_matrix = np.random.rand(20, 3)
        
        with pytest.raises(ValueError, match="Meta-learner must be fitted before predict_proba"):
            meta.predict_proba(test_matrix)
    
    def test_get_coefficients_before_fit_returns_none(self):
        """Test that getting coefficients before fitting returns None."""
        meta = MetaLearner(random_state=42)
        
        assert meta.get_coefficients() is None
    
    def test_meta_learner_never_sees_same_sample_predictions(self):
        """
        Test that meta-learner is trained on OOF predictions only.
        
        This is a conceptual test - we verify that the meta-learner
        can be trained on an OOF matrix where each prediction comes
        from a model that didn't see that sample during training.
        """
        # Create OOF matrix where predictions are from models
        # that didn't train on those samples
        np.random.seed(42)
        n_samples = 100
        n_models = 3
        
        # Simulate OOF predictions (each from different fold)
        oof_matrix = np.random.rand(n_samples, n_models)
        y_true = np.random.randint(0, 2, n_samples)
        
        # Train meta-learner
        meta = MetaLearner(random_state=42)
        meta.fit(oof_matrix, y_true)
        
        # Verify meta-learner is fitted and can make predictions
        assert meta.is_fitted
        
        # Make predictions on the same OOF matrix
        # (this simulates evaluating meta-learner on training data)
        predictions = meta.predict(oof_matrix)
        
        # The meta-learner should produce reasonable predictions
        assert predictions.shape == (n_samples,)
        assert np.all((predictions == 0) | (predictions == 1))


class TestFullTrainingSetRetrainer:
    """Test that retrained models use consistent preprocessing."""
    
    def test_retrainer_initialization(self):
        """Test retrainer initialization."""
        retrainer = FullTrainingSetRetrainer(
            n_features=15,
            smote_threshold=25.0,
            random_state=42,
            categorical_columns=['col1', 'col2']
        )
        
        assert retrainer.n_features == 15
        assert retrainer.smote_threshold == 25.0
        assert retrainer.random_state == 42
        assert retrainer.categorical_columns == ['col1', 'col2']
        assert len(retrainer.retrained_models) == 0
    
    def test_retrain_single_model(self):
        """Test retraining a single model on full training set."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Retrain a model
        model = retrainer.retrain_model(
            model_name="xgboost",
            X_train=X_train_df,
            y_train=y_train
        )
        
        # Verify model is trained
        assert model is not None
        assert hasattr(model, 'predict')
        
        # Verify model is stored
        stored_model = retrainer.get_retrained_model("xgboost")
        assert stored_model is model
    
    def test_retrain_multiple_models(self):
        """Test retraining multiple models."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Retrain multiple models
        model_names = ["xgboost", "random_forest"]
        for model_name in model_names:
            retrainer.retrain_model(
                model_name=model_name,
                X_train=X_train_df,
                y_train=y_train
            )
        
        # Verify all models are stored
        all_models = retrainer.get_all_retrained_models()
        assert len(all_models) == 2
        assert "xgboost" in all_models
        assert "random_forest" in all_models
    
    def test_consistent_preprocessing_across_models(self):
        """Test that all retrained models use the same preprocessor."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Retrain first model
        retrainer.retrain_model("xgboost", X_train_df, y_train)
        preprocessor1 = retrainer.get_preprocessor()
        
        # Retrain second model
        retrainer.retrain_model("random_forest", X_train_df, y_train)
        preprocessor2 = retrainer.get_preprocessor()
        
        # Verify same preprocessor is used
        assert preprocessor1 is preprocessor2
        assert preprocessor1 is not None
    
    def test_consistent_feature_selection_across_models(self):
        """Test that all retrained models use the same feature selection."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Retrain first model
        retrainer.retrain_model("xgboost", X_train_df, y_train)
        features1 = retrainer.get_selected_features()
        
        # Retrain second model
        retrainer.retrain_model("random_forest", X_train_df, y_train)
        features2 = retrainer.get_selected_features()
        
        # Verify same features are selected
        assert features1 is features2
        assert features1 is not None
        assert len(features1) == 10
    
    def test_retrain_with_best_params(self):
        """Test retraining with best hyperparameters."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Define best params
        best_params = {
            'n_estimators': 50,
            'max_depth': 5
        }
        
        # Retrain with params
        model = retrainer.retrain_model(
            model_name="xgboost",
            X_train=X_train_df,
            y_train=y_train,
            best_params=best_params
        )
        
        # Verify params are applied
        assert model.n_estimators == 50
        assert model.max_depth == 5
    
    def test_get_nonexistent_model_returns_none(self):
        """Test that getting a non-existent model returns None."""
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        model = retrainer.get_retrained_model("nonexistent_model")
        assert model is None
    
    def test_get_all_retrained_models_returns_copy(self):
        """Test that get_all_retrained_models returns a copy."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Retrain a model
        retrainer.retrain_model("xgboost", X_train_df, y_train)
        
        # Get models dict
        models1 = retrainer.get_all_retrained_models()
        models2 = retrainer.get_all_retrained_models()
        
        # Modify first dict
        models1["fake_model"] = None
        
        # Second dict should be unchanged
        assert "fake_model" not in models2
        assert len(models2) == 1
    
    def test_preprocessor_fitted_on_full_training_set(self):
        """Test that preprocessor is fitted on the full training set."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Before retraining, preprocessor should be None
        assert retrainer.get_preprocessor() is None
        
        # Retrain a model
        retrainer.retrain_model("xgboost", X_train_df, y_train)
        
        # After retraining, preprocessor should be fitted
        preprocessor = retrainer.get_preprocessor()
        assert preprocessor is not None
        
        # Verify preprocessor can transform data
        X_transformed = preprocessor.transform(X_train_df)
        assert X_transformed.shape[0] == X_train_df.shape[0]
    
    def test_feature_selector_fitted_on_full_training_set(self):
        """Test that feature selector is fitted on the full training set."""
        # Create synthetic dataset
        X_train, y_train = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Convert to DataFrame
        X_train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(20)])
        
        retrainer = FullTrainingSetRetrainer(
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Before retraining, selected features should be None
        assert retrainer.get_selected_features() is None
        
        # Retrain a model
        retrainer.retrain_model("xgboost", X_train_df, y_train)
        
        # After retraining, features should be selected
        selected_features = retrainer.get_selected_features()
        assert selected_features is not None
        assert len(selected_features) == 10
        
        # Verify all selected features are valid indices
        assert np.all(selected_features >= 0)
        assert np.all(selected_features < X_train_df.shape[1])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
