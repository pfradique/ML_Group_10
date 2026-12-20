"""Reusable temporal validation for repeat purchase prediction."""

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit

# Project validation configuration
RANDOM_STATE = 33
HOLDOUT_SIZE = 0.20
PREDICTION_HORIZON = pd.Timedelta(days=90)
N_SPLITS = 5

def temporal_holdout_split(
    X,
    y,
    holdout_size=HOLDOUT_SIZE,
    prediction_horizon=PREDICTION_HORIZON
):
    """Create chronological development and hold-out sets."""

    # Sort observations chronologically
    assert X["purchase_date"].notna().all()

    X = X.sort_values("purchase_date", kind="stable")
    y = y.loc[X.index]

    # Identify the temporal cutoff
    split_position = int(len(X) * (1 - holdout_size))
    cutoff_date = X["purchase_date"].iloc[split_position]

    # Define temporal masks
    development_mask = (
        X["purchase_date"] < cutoff_date - prediction_horizon
    )

    holdout_mask = (
        X["purchase_date"] >= cutoff_date
    )

    gap_mask = ~(development_mask | holdout_mask)

    # Create temporal partitions
    X_dev = X.loc[development_mask].copy()
    y_dev = y.loc[development_mask].copy()

    X_holdout = X.loc[holdout_mask].copy()
    y_holdout = y.loc[holdout_mask].copy()

    X_gap = X.loc[gap_mask].copy()

    # Validate temporal separation
    assert len(X_dev) + len(X_gap) + len(X_holdout) == len(X)

    assert len(X_dev) > 0 and len(X_holdout) > 0

    assert (
        X_dev["purchase_date"].max() + prediction_horizon
        < X_holdout["purchase_date"].min()
    )

    return X_dev, y_dev, X_holdout, y_holdout, X_gap


def build_temporal_folds(
    X_dev,
    n_splits=N_SPLITS,
    prediction_horizon=PREDICTION_HORIZON
):
    """Build expanding temporal folds with a prediction gap."""

    # Extract chronologically ordered unique dates
    purchase_dates = X_dev["purchase_date"]
    unique_dates = pd.Index(
        purchase_dates.unique()
    ).sort_values()

    # Initialize temporal cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    temporal_folds = []

    for _, val_idx in tscv.split(unique_dates):

        # Identify validation boundaries
        val_start = unique_dates[val_idx[0]]
        val_end = unique_dates[val_idx[-1]]

        # Define training and validation masks
        train_mask = (
            purchase_dates < val_start - prediction_horizon
        )

        val_mask = purchase_dates.between(
            val_start, val_end
        )

        # Convert masks into positional indices
        train_positions = np.flatnonzero(train_mask)
        val_positions = np.flatnonzero(val_mask)

        temporal_folds.append(
            (train_positions, val_positions)
        )

    return temporal_folds


def validate_temporal_folds(
    X_dev,
    y_dev,
    temporal_folds,
    prediction_horizon=PREDICTION_HORIZON
):
    """Validate temporal separation and fold integrity."""

    validation_results = []

    for fold, (train_idx, val_idx) in enumerate(
        temporal_folds, start=1
    ):

        X_train = X_dev.iloc[train_idx]
        X_val = X_dev.iloc[val_idx]

        y_train = y_dev.iloc[train_idx]
        y_val = y_dev.iloc[val_idx]

        # Validate non-empty partitions
        assert len(X_train) > 0
        assert len(X_val) > 0

        # Validate absence of overlapping observations
        assert len(np.intersect1d(train_idx, val_idx)) == 0

        # Validate temporal separation
        train_end = X_train["purchase_date"].max()
        val_start = X_val["purchase_date"].min()

        assert train_end + prediction_horizon < val_start

        # Validate class representation
        assert y_train.nunique() == 2
        assert y_val.nunique() == 2

        # Store validation results
        validation_results.append({
            "Fold": fold,
            "Train Size": len(X_train),
            "Validation Size": len(X_val),
            "Train End": train_end,
            "Validation Start": val_start,
            "Gap Days": (val_start - train_end).days,
            "Train Positive Rate": y_train.mean(),
            "Validation Positive Rate": y_val.mean(),
            "Status": "Passed"
        })

    return pd.DataFrame(validation_results)