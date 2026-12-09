import sys
import pickle
from pathlib import Path

import pandas as pd
import numpy as np

from src.exception import CustomerException
from src.logger import logging
from src.entity.config_entity import Prediction_config


class CustomerData:

    def __init__(self):
        prediction_config = Prediction_config()
        prediction_schema = (
            prediction_config
            .get_prediction_schema()["prediction_schema"]["columns"]
        )

        self.prediction_schema = prediction_schema
        self.feature_columns = list(prediction_schema.keys())

    def get_input_dataset(self, input_data):

        try:
            columns = self.feature_columns

            if isinstance(input_data, dict):
                missing = set(columns) - set(input_data)
                extra = set(input_data) - set(columns)

                if missing or extra:
                    raise ValueError(
                        f"Missing features: {sorted(missing)}; "
                        f"Unexpected features: {sorted(extra)}"
                    )

                input_dataset = pd.DataFrame(
                    [[input_data[column] for column in columns]],
                    columns=columns,
                )

            elif isinstance(input_data, pd.DataFrame):
                missing = set(columns) - set(input_data.columns)
                extra = set(input_data.columns) - set(columns)

                if missing or extra:
                    raise ValueError(
                        f"Missing features: {sorted(missing)}; "
                        f"Unexpected features: {sorted(extra)}"
                    )

                input_dataset = input_data[columns].copy()

            else:
                raise TypeError(
                    "Input must be a dictionary or DataFrame."
                )

            input_dataset = input_dataset.apply(
                pd.to_numeric,
                errors="raise",
            ).astype("float64")

            if input_dataset.isnull().any().any():
                raise ValueError("Input contains missing values.")

            if np.isinf(input_dataset.to_numpy()).any():
                raise ValueError("Input contains infinite values.")

            return input_dataset

        except Exception as error:
            raise CustomerException(error, sys) from error


class PredictionPipeline:

    def __init__(self):
        self.customer_data = CustomerData()
        self.model_bundle = None

    def get_trained_model(self):

        try:
            project_root = Path(__file__).resolve().parents[2]

            model_path = (
                project_root
                / "notebook"
                / "models"
                / "customer_segmentation_bundle.pkl"
            )

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model bundle not found: {model_path}"
                )

            with open(model_path, "rb") as file:
                model_bundle = pickle.load(file)

            required_keys = [
                "preprocessor",
                "pca",
                "kmeans",
                "feature_columns",
                "cluster_mapping",
            ]

            missing_keys = [
                key
                for key in required_keys
                if key not in model_bundle
            ]

            if missing_keys:
                raise ValueError(
                    f"Missing model components: {missing_keys}"
                )

            # Notebook cluster mapping.
            model_bundle["cluster_mapping"] = {
                0: "Low-Budget Customer",
                1: "Premium Customer",
                2: "Moderate-Budget Customer",
            }

            self.model_bundle = model_bundle

            logging.info(
                "Complete customer segmentation bundle loaded."
            )

            return model_bundle

        except Exception as error:
            raise CustomerException(error, sys) from error

    def _transform_and_predict(self, input_dataframe):

        bundle = self.model_bundle

        preprocessor = bundle["preprocessor"]
        pca = bundle["pca"]
        kmeans = bundle["kmeans"]
        feature_columns = list(bundle["feature_columns"])

        missing_columns = [
            column
            for column in feature_columns
            if column not in input_dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing model features: {missing_columns}"
            )

        input_dataframe = input_dataframe[
            feature_columns
        ].astype("float64")

        transformed_array = preprocessor.transform(
            input_dataframe
        )

        pca_feature_names = list(pca.feature_names_in_)
        transformed_dataframe = pd.DataFrame(
            transformed_array,
            columns=pca_feature_names,
        )

        reduced_array = pca.transform(
            transformed_dataframe
        )

        if hasattr(kmeans, "feature_names_in_"):
            kmeans_feature_names = list(
                kmeans.feature_names_in_
            )
        else:
            kmeans_feature_names = ["PC1", "PC2"]

        reduced_dataframe = pd.DataFrame(
            reduced_array,
            columns=kmeans_feature_names,
        )

        predicted_clusters = kmeans.predict(
            reduced_dataframe
        )

        return predicted_clusters

    def predict(self, input_data):

        try:
            input_dataframe = (
                self.customer_data
                .get_input_dataset(input_data)
            )

            if self.model_bundle is None:
                self.get_trained_model()

            predicted_clusters = self._transform_and_predict(
                input_dataframe
            )

            cluster = int(predicted_clusters[0])

            cluster_mapping = (
                self.model_bundle["cluster_mapping"]
            )

            if cluster not in cluster_mapping:
                raise ValueError(
                    f"Unexpected cluster value: {cluster}"
                )

            category = cluster_mapping[cluster]

            logging.info(
                f"Customer cluster predicted: {cluster}"
            )

            return {
                "cluster": cluster,
                "category": category,
                "message": (
                    f"This customer belongs to the "
                    f"{category} segment."
                ),
            }

        except Exception as error:
            raise CustomerException(error, sys) from error

    def predict_dataframe(self, input_dataframe):

        try:
            input_dataframe = (
                self.customer_data
                .get_input_dataset(input_dataframe)
            )

            if self.model_bundle is None:
                self.get_trained_model()

            predicted_clusters = self._transform_and_predict(
                input_dataframe
            )

            clusters = [
                int(cluster)
                for cluster in predicted_clusters
            ]

            cluster_mapping = (
                self.model_bundle["cluster_mapping"]
            )

            categories = [
                cluster_mapping[cluster]
                for cluster in clusters
            ]

            result = input_dataframe.copy()
            result["Cluster"] = clusters
            result["Category"] = categories

            return result

        except Exception as error:
            raise CustomerException(error, sys) from error

