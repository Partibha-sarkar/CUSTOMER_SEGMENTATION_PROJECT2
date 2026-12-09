import sys
import os

from pandas import DataFrame

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ClassificationMetricArtifact
)

from src.exception import CustomerException
from src.logger import logging
from src.utils.main_utils import MainUtils, load_numpy_array_data


class CustomerSegmentationModel:

    def __init__(
        self,
        preprocessing_object: object,
        trained_model_object: object
    ):
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, X: DataFrame) -> DataFrame:

        logging.info(
            "Entered predict method of CustomerSegmentationModel"
        )

        try:
            logging.info("Transforming input features")

            transformed_feature = self.preprocessing_object.transform(X)

            logging.info("Making cluster predictions")

            predictions = self.trained_model_object.predict(
                transformed_feature
            )

            return predictions

        except Exception as e:
            raise CustomerException(e, sys) from e

    def __repr__(self):
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        return f"{type(self.trained_model_object).__name__}()"


class ModelTrainer:

    def __init__(self, data_transformation_artifact: DataTransformationArtifact, model_trainer_config: ModelTrainerConfig):
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config
        self.utils = MainUtils()
        self.model_config = self.utils.read_model_config_file()

    def initiate_model_trainer(self) -> ModelTrainerArtifact:

        logging.info(
            "Entered initiate_model_trainer method of ModelTrainer class"
        )

        try:

            # 1. Load transformed training and testing data

            train_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_train_file_path
            )

            test_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_test_file_path
            )

            # 2. Separate independent and dependent variables

            x_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]

            x_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            y_train = y_train.astype(int)
            y_test = y_test.astype(int)

            logging.info("Training and testing data loaded successfully")

            # 3. Initialize Logistic Regression

            model_params = self.model_config["train_model"]["LogisticRegression"]
            model = LogisticRegression(**model_params)

            # 4. Train the model

            model.fit(x_train, y_train)

            logging.info("Logistic Regression model trained successfully")

            # 5. Predict on test data

            predictions = model.predict(x_test)

            # 6. Calculate accuracy

            accuracy = accuracy_score(y_test, predictions)

            logging.info(f"Model accuracy: {accuracy}")

            # 7. Check expected accuracy

            if accuracy < self.model_trainer_config.expected_accuracy:

                raise ValueError(
                    f"Model accuracy {accuracy:.3f} is below the required "
                    f"{self.model_trainer_config.expected_accuracy:.3f}"
                )

            # 8. Load preprocessing object

            preprocessing_obj = self.utils.load_object(
                file_path=self.data_transformation_artifact.transformed_object_file_path
            )

            # 9. Create complete prediction model

            customer_segmentation_model = CustomerSegmentationModel(
                preprocessing_object=preprocessing_obj,
                trained_model_object=model
            )

            logging.info(
                "Customer Segmentation Model created successfully"
            )

            # 10. Create directory for saving model

            trained_model_path = os.path.dirname(
                self.model_trainer_config.trained_model_file_path
            )

            os.makedirs(trained_model_path, exist_ok=True)

            # 11. Save complete model

            self.utils.save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=customer_segmentation_model
            )

            logging.info(
                f"Model saved successfully at: "
                f"{self.model_trainer_config.trained_model_file_path}"
            )

            # 12. Calculate evaluation metrics

            metric_artifact = ClassificationMetricArtifact(

                f1_score=f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                precision_score=precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                recall_score=recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            )

            # 13. Create ModelTrainerArtifact

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact
            )

            logging.info("Model training completed successfully")

            logging.info(
                f"Model trainer artifact: {model_trainer_artifact}"
            )

            return model_trainer_artifact

        except Exception as e:

            raise CustomerException(e, sys) from e
