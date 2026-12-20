import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.utils.validation import check_is_fitted

from project_preprocessing import ProjectPreprocessor

from project_validation import (
    build_temporal_folds,
    validate_temporal_folds,
    RANDOM_STATE
)

def get_feature_groups(feature_names, original_features):
    """Map processed columns to original feature groups."""

    groups = {
        feature: []
        for feature in original_features
    }

    for i, name in enumerate(feature_names):

        if name.startswith("numerical__"):
            original_name = name.split("__", 2)[-1]

            original_name = original_name.removeprefix(
                "missingindicator_"
            )

        elif name.startswith("categorical__"):
            original_name = name.removeprefix(
                "categorical__"
            )

        else:
            raise ValueError(f"Unknown feature: {name}")

        if original_name not in groups:
            raise ValueError(f"Unmapped feature: {name}")

        groups[original_name].append(i)

    if not all(groups.values()):
        raise ValueError("Some feature groups are empty.")

    return groups

def mutual_information_scores(X, y, random_state=RANDOM_STATE):
    """Estimate mutual information using feature-specific types."""

    discrete_mask = (
        X.columns.str.startswith("categorical__")
        | X.columns.str.contains("missingindicator_")
        | (X.nunique().to_numpy() <= 2)
    )

    X_mi = X.copy()

    for col in X.columns[discrete_mask]:
        X_mi[col] = pd.factorize(X_mi[col])[0]

    return mutual_info_classif(
        X_mi,
        y,
        discrete_features=discrete_mask,
        n_neighbors=3,
        random_state=random_state
    )
    
def prepare_inner_folds(X, y, recipe, feature_groups, n_splits=3):
    """Prepare leakage-safe inner temporal datasets."""

    inner_folds = build_temporal_folds(
        X,
        n_splits=n_splits
    )

    valid_folds = [
        (train_idx, val_idx)
        for train_idx, val_idx in inner_folds
        if (
            len(train_idx) > 0
            and len(val_idx) > 0
            and y.iloc[train_idx].nunique() == 2
            and y.iloc[val_idx].nunique() == 2
        )
    ]

    if len(valid_folds) < 2:
        raise ValueError(
            "Insufficient valid inner temporal folds."
        )

    validate_temporal_folds(X, y, valid_folds)

    prepared_folds = []

    for train_idx, val_idx in valid_folds:

        preprocessor = ProjectPreprocessor(recipe)

        X_train = preprocessor.fit_transform(
            X.iloc[train_idx]
        )

        X_val = preprocessor.transform(
            X.iloc[val_idx]
        )

        groups = get_feature_groups(
            preprocessor.get_feature_names_out(),
            feature_groups
        )

        prepared_folds.append({
            "X_train": X_train,
            "X_val": X_val,
            "y_train": y.iloc[train_idx],
            "y_val": y.iloc[val_idx],
            "Groups": groups
        })

    return prepared_folds

def evaluate_subset(
    selected_groups,
    prepared_folds,
    random_state=RANDOM_STATE
):
    """Evaluate a feature subset using inner ROC-AUC."""

    scores = []

    for fold in prepared_folds:

        indices = [
            idx
            for group in selected_groups
            for idx in fold["Groups"][group]
        ]

        model = LogisticRegression(
            max_iter=2000,
            random_state=random_state
        )

        model.fit(
            fold["X_train"][:, indices],
            fold["y_train"]
        )

        probabilities = model.predict_proba(
            fold["X_val"][:, indices]
        )[:, 1]

        scores.append(
            roc_auc_score(
                fold["y_val"],
                probabilities
            )
        )

    return np.mean(scores)

def backward_selection(
    feature_groups,
    prepared_folds,
    min_groups=5,
    tolerance=0.001,
    random_state=RANDOM_STATE
):
    """Search backward and retain a parsimonious subset."""

    selected = list(feature_groups)

    history = [{
        "Step": len(selected),
        "Removed Feature": None,
        "Inner ROC-AUC": evaluate_subset(
            selected,
            prepared_folds,
            random_state
        ),
        "Selected Groups": tuple(selected)
    }]

    while len(selected) > min_groups:

        candidate_scores = {
            feature: evaluate_subset(
                [f for f in selected if f != feature],
                prepared_folds,
                random_state
            )
            for feature in selected
        }

        best_removal = max(
            candidate_scores,
            key=candidate_scores.get
        )

        selected.remove(best_removal)

        history.append({
            "Step": len(selected),
            "Removed Feature": best_removal,
            "Inner ROC-AUC": candidate_scores[best_removal],
            "Selected Groups": tuple(selected)
        })

    history = pd.DataFrame(history)

    best_auc = history["Inner ROC-AUC"].max()

    eligible = history.loc[
        history["Inner ROC-AUC"] >= best_auc - tolerance
    ]

    best_subset = eligible.sort_values("Step").iloc[0]

    return best_subset["Selected Groups"], history

class ProjectFeatureSelection(TransformerMixin, BaseEstimator):
    """Sequential temporal feature selection transformer."""

    def __init__(
        self,
        recipe,
        selection_recipe,
        n_inner_splits=3,
        random_state=RANDOM_STATE
    ):
        self.recipe = recipe
        self.selection_recipe = selection_recipe
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state

    def fit(self, X, y):

        if isinstance(y, pd.Series):
            y = y.loc[X.index]
        else:
            y = pd.Series(y, index=X.index)

        config = self.selection_recipe

        if (
            config["method"] != "sequential"
            or config["order"] != [
                "sequential_backward",
                "mutual_information",
                "random_forest"
            ]
            or config["backward"]["scoring"] != "roc_auc"
        ):
            raise ValueError("Unsupported selection recipe.")

        feature_groups = (
            self.recipe["numeric"]
            + self.recipe["categorical"]
        )

        # Stage 1: Backward Selection
        prepared_folds = prepare_inner_folds(
            X,
            y,
            self.recipe,
            feature_groups,
            self.n_inner_splits
        )

        (
            self.backward_groups_,
            self.backward_history_
        ) = backward_selection(
            feature_groups,
            prepared_folds,
            min_groups=config["backward"]["min_groups"],
            tolerance=config["backward"]["tolerance"],
            random_state=self.random_state
        )

        # Refit preprocessing on all training observations
        self.preprocessor_ = ProjectPreprocessor(
            self.recipe
        )

        X_processed = self.preprocessor_.fit_transform(X)

        feature_names = (
            self.preprocessor_.get_feature_names_out()
        )

        groups = get_feature_groups(
            feature_names,
            feature_groups
        )

        backward_indices = sorted([
            idx
            for group in self.backward_groups_
            for idx in groups[group]
        ])

        X_backward = pd.DataFrame(
            X_processed[:, backward_indices],
            columns=feature_names[backward_indices],
            index=X.index
        )

        self.backward_features_ = (
            X_backward.columns.to_numpy()
        )

        # Stage 2: Mutual Information
        mi_scores = mutual_information_scores(
            X_backward,
            y,
            self.random_state
        )

        mi_k = config["mutual_information"]["k"]

        mi_indices = np.sort(
            np.argsort(
                -mi_scores,
                kind="stable"
            )[:mi_k]
        )

        X_mi = X_backward.iloc[:, mi_indices]

        self.mi_features_ = X_mi.columns.to_numpy()

        # Stage 3: Random Forest
        rf_config = config["random_forest"]

        self.rf_selector_ = RandomForestClassifier(
            n_estimators=rf_config["n_estimators"],
            criterion="gini",
            random_state=self.random_state,
            n_jobs=-1
        )

        self.rf_selector_.fit(X_mi, y)

        ranking = np.argsort(
            -self.rf_selector_.feature_importances_,
            kind="stable"
        )

        self.selected_features_ = X_mi.columns[
            ranking[:rf_config["k"]]
        ].to_numpy()

        # Preserve final feature order
        self.selected_indices_ = (
            pd.Index(feature_names).get_indexer(
                self.selected_features_
            )
        )

        if (self.selected_indices_ < 0).any():
            raise ValueError("Invalid selected feature names.")

        return self

    def transform(self, X):

        check_is_fitted(self, "selected_indices_")

        X_processed = self.preprocessor_.transform(X)

        return X_processed[:, self.selected_indices_]

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "selected_features_")

        return self.selected_features_.copy()