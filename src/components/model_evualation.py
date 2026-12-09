import os, sys
import numpy as np
from dataclasses import dataclass
from typing import Optional
from sklearn.metrics import f1_score, precision_score, recall_score

from src.entity.config_entity import ModelEvaluationConfig
from src.entity.artifact_entity import ModelTrainerArtifact, DataIngestionArtifact, ModelEvaluationArtifact, DataTransformationArtifact, ClassificationMetricArtifact
from src.constant.training_pipeline import MODEL_TRAINER_EXPECTED_SCORE
from src.exception import CustomerException
from src.logger import logging
from src.utils.main_utils import MainUtils, load_numpy_array_data


@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    best_model_f1_score: Optional[float]
    is_model_accepted: bool
    changed_accuracy: float
    best_model_metric_artifact: ClassificationMetricArtifact


class ModelEvaluation:
    def __init__(self, model_eval_config: ModelEvaluationConfig, data_ingestion_artifact: DataIngestionArtifact, model_trainer_artifact: ModelTrainerArtifact, data_transformation_artifact: DataTransformationArtifact):
        self.model_eval_config = model_eval_config
        self.data_ingestion_artifact = data_ingestion_artifact
        self.model_trainer_artifact = model_trainer_artifact
        self.data_transformation_artifact = data_transformation_artifact
        self.utils = MainUtils()

    def evaluate_model(self) -> EvaluateModelResponse:
        try:
            test_arr = load_numpy_array_data(self.data_transformation_artifact.transformed_test_file_path)
            if test_arr.ndim != 2 or test_arr.shape[1] < 2:
                raise ValueError("Invalid transformed test dataset.")

            x_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(int)
            trained_model = self.utils.load_object(self.model_trainer_artifact.trained_model_file_path)

            if not hasattr(trained_model, "trained_model_object"):
                raise ValueError("Saved model does not contain a trained classifier.")

            predictions = trained_model.trained_model_object.predict(x_test)
            f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)
            precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
            recall = recall_score(y_test, predictions, average="weighted", zero_division=0)

            metric_artifact = ClassificationMetricArtifact(f1_score=f1, precision_score=precision, recall_score=recall)
            is_accepted = f1 >= MODEL_TRAINER_EXPECTED_SCORE

            result = EvaluateModelResponse(
                trained_model_f1_score=f1,
                best_model_f1_score=None,
                is_model_accepted=is_accepted,
                changed_accuracy=0.0,
                best_model_metric_artifact=metric_artifact
            )

            logging.info(f"Model evaluation completed: {result}")
            return result

        except Exception as e:
            raise CustomerException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            result = self.evaluate_model()
            model_path = self.model_trainer_artifact.trained_model_file_path

            artifact = ModelEvaluationArtifact(
                is_model_accepted=result.is_model_accepted,
                best_model_path=model_path,
                trained_model_path=model_path,
                changed_accuracy=result.changed_accuracy,
                best_model_metric_artifact=result.best_model_metric_artifact
            )

            logging.info(f"Model evaluation artifact: {artifact}")
            return artifact

        except Exception as e:
            raise CustomerException(e, sys) from e
