import os, sys
import numpy as np
from pandas import DataFrame
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from src.constant.training_pipeline import TARGET_COLUMN, MODEL_FILE_PATH
from src.entity.config_entity import PCAConfig
from src.exception import CustomerException
from src.logger.logger import logging
from src.utils.main_utils import MainUtils


class CreateClusters:
    def __init__(self):
        self.pca_config = PCAConfig()
        self.pca = PCA(**self.pca_config.__dict__)
        self.model = KMeans(n_clusters=3, random_state=42, n_init=10)
        self.model_dir = os.path.dirname(MODEL_FILE_PATH)
        self.model_path = os.path.join(self.model_dir, "clustering_pipeline.pkl")
        self.utils = MainUtils()
        self.feature_columns = None
        self.is_fitted = False

    def validate_data(self, data: DataFrame):
        if not isinstance(data, DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if data.empty:
            raise ValueError("Input data is empty.")
        if data.columns.duplicated().any():
            raise ValueError("Input data contains duplicate columns.")
        if TARGET_COLUMN in data.columns:
            raise ValueError(f"Input must not contain target column: {TARGET_COLUMN}.")
        try:
            values = data.to_numpy(dtype=float)
        except (ValueError, TypeError) as e:
            raise ValueError("All input features must be numeric.") from e
        if not np.isfinite(values).all():
            raise ValueError("Input data contains NaN or infinite values.")

    def fit_transform(self, preprocessed_data: DataFrame) -> DataFrame:
        try:
            self.validate_data(preprocessed_data)
            if min(preprocessed_data.shape) < self.pca_config.n_components:
                raise ValueError("Insufficient samples or features for the configured PCA components.")

            self.feature_columns = list(preprocessed_data.columns)
            reduced_data = self.pca.fit_transform(preprocessed_data)
            labels = self.model.fit_predict(reduced_data)

            os.makedirs(self.model_dir, exist_ok=True)
            model_bundle = {"pca": self.pca, "kmeans": self.model, "feature_columns": self.feature_columns}
            self.utils.save_object(self.model_path, model_bundle)

            self.is_fitted = True
            result = preprocessed_data.copy()
            result[TARGET_COLUMN] = labels.astype(int)

            logging.info("PCA and KMeans trained and saved successfully.")
            return result

        except Exception as e:
            raise CustomerException(e, sys) from e

    def load_models(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Clustering model not found: {self.model_path}. Run training first.")

            model_bundle = self.utils.load_object(self.model_path)
            required_keys = {"pca", "kmeans", "feature_columns"}
            if not isinstance(model_bundle, dict) or not required_keys.issubset(model_bundle):
                raise ValueError("Invalid clustering model artifact.")

            self.pca = model_bundle["pca"]
            self.model = model_bundle["kmeans"]
            self.feature_columns = model_bundle["feature_columns"]
            self.is_fitted = True

            logging.info("PCA and KMeans models loaded successfully.")

        except Exception as e:
            raise CustomerException(e, sys) from e

    def transform(self, preprocessed_data: DataFrame) -> DataFrame:
        try:
            self.validate_data(preprocessed_data)

            if not self.is_fitted:
                self.load_models()

            if list(preprocessed_data.columns) != self.feature_columns:
                raise ValueError("Input feature names or order do not match the training data.")

            reduced_data = self.pca.transform(preprocessed_data)
            labels = self.model.predict(reduced_data)

            result = preprocessed_data.copy()
            result[TARGET_COLUMN] = labels.astype(int)

            return result

        except Exception as e:
            raise CustomerException(e, sys) from e