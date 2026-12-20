"""Reusable preprocessing pipeline for repeat purchase prediction."""

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

from preprocessing import ENCODERS, SCALERS

def correct_numerical_precision(X, recipe):
    """Correct small negative values caused by floating-point errors."""

    X = X.copy()

    column = recipe["precision_column"]
    tolerance = recipe["precision_tolerance"]

    mask = (
        (X[column] < 0) &
        (X[column] >= -tolerance)
    )

    X.loc[mask, column] = 0.0

    return X

def identify_transformation_candidates(X, recipe):
    """Identify eligible features using training data only."""

    numeric_data = X[recipe["numeric"]]

    skewness = numeric_data.skew()
    unique_values = numeric_data.nunique()

    eligible = (
        (skewness.abs() > recipe["skewness_threshold"]) &
        (unique_values > 2) &
        (~skewness.index.isin(
            recipe["transformation_excluded"]
        ))
    )

    return eligible[eligible].index.tolist()

class ProjectPreprocessor(TransformerMixin, BaseEstimator):
    """Fit the selected preprocessing recipe within each training fold."""

    def __init__(self, recipe):
        self.recipe = recipe
        
    def _build_pipeline(self, X):
        """Build the preprocessing pipeline using training data."""

        recipe = self.recipe

        numerical_cols = recipe["numeric"]
        categorical_cols = recipe["categorical"]

        # Identify transformation candidates
        selected_cols = identify_transformation_candidates(X, recipe)

        selected_positions = [
            numerical_cols.index(col)
            for col in selected_cols
        ]

        # Store selected transformation features
        self.transformation_features_ = selected_cols

        # Create numerical transformation
        transformation = ColumnTransformer([
            ("transform", PowerTransformer(
                method=recipe["transformation"],
                standardize=False
            ), selected_positions)
        ], remainder="passthrough")

        # Build numerical pipeline
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy=recipe["numerical_imputation"],
                add_indicator=recipe["add_indicator"],
                keep_empty_features=recipe["keep_empty_features"]
            )),
            ("transformation", transformation),
            ("scaler", SCALERS[recipe["scaler"]]())
        ])

        # Build categorical pipeline
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", clone(ENCODERS[recipe["encoding"]])),
            ("scaler", SCALERS[recipe["scaler"]]())
        ])

        # Combine numerical and categorical pipelines
        return ColumnTransformer([
            ("numerical", numerical_pipeline, numerical_cols),
            ("categorical", categorical_pipeline, categorical_cols)
        ], remainder="drop")
        
        
        
    def fit(self, X, y=None):
        """Learn preprocessing parameters from training data only."""

        # Correct floating-point precision errors
        X_corrected = correct_numerical_precision(X, self.recipe)

        # Build the preprocessing pipeline
        self.preprocessor_ = self._build_pipeline(X_corrected)

        # Fit preprocessing transformations
        self.preprocessor_.fit(X_corrected, y)

        return self
    
    def transform(self, X):
        """Apply the fitted preprocessing pipeline to new data."""

        # Ensure the preprocessing pipeline has been fitted
        check_is_fitted(self, "preprocessor_")

        # Apply the same numerical precision correction
        X_corrected = correct_numerical_precision(X, self.recipe)

        # Apply learned preprocessing transformations
        return self.preprocessor_.transform(X_corrected)
    
    
    def get_feature_names_out(self, input_features=None):
        """Return the names of the preprocessed features."""

        check_is_fitted(self, "preprocessor_")

        return self.preprocessor_.get_feature_names_out(
            input_features
        )