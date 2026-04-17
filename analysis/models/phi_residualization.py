"""
Residualize pheromone field values against neighbourhood features.

Regresses phi on local density and neighbour-state fraction using grouped
cross-validation, then replaces phi with the residuals. This removes
collinearity between phi and neighbourhood covariates in downstream
hazard models.
"""

import numpy as np
import pandas as pd
from typing import List
import logging
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


class PhiResidualizer:
    """Residualizes phi against density and neighbor features to prevent collinearity."""

    def __init__(self, n_folds: int = 5, random_state: int = 42):
        self.n_folds = n_folds
        self.random_state = random_state

    def residualize_phi_against_features(self,
                                        events_with_phi: pd.DataFrame,
                                        feature_columns: List[str],
                                        group_column: str = 'ant_id') -> pd.DataFrame:
        """Residualize phi against specified features using grouped cross-validation."""

        logger.info("Residualizing phi against %d features: %s", len(feature_columns), feature_columns)

        df = events_with_phi.copy()

        required_cols = ['phi'] + feature_columns
        initial_length = len(df)
        df = df.dropna(subset=required_cols)
        if len(df) < initial_length:
            logger.warning("Dropped %d rows with missing data", initial_length - len(df))

        if len(df) == 0:
            raise ValueError("No valid data remaining after removing missing values")

        groups = df[group_column].values
        gkf = GroupKFold(n_splits=self.n_folds)

        phi_residuals = np.full(len(df), np.nan)
        r2_scores_list = []

        for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, groups=groups)):
            X_train = df.iloc[train_idx][feature_columns].values
            y_train = df.iloc[train_idx]['phi'].values
            X_test = df.iloc[test_idx][feature_columns].values
            y_test = df.iloc[test_idx]['phi'].values

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            reg = LinearRegression()
            reg.fit(X_train_scaled, y_train)

            y_pred = reg.predict(X_test_scaled)
            residuals = y_test - y_pred
            phi_residuals[test_idx] = residuals

            r2 = r2_score(y_test, y_pred)
            r2_scores_list.append(r2)
            logger.info("  Fold %d: R2 = %.4f, mean residual = %.6f", fold_idx + 1, r2, np.mean(residuals))

        df['phi_residual'] = phi_residuals

        mean_r2 = np.mean(r2_scores_list)
        std_r2 = np.std(r2_scores_list)
        logger.info("Residualization complete: mean R2 = %.4f +/- %.4f", mean_r2, std_r2)

        return df
