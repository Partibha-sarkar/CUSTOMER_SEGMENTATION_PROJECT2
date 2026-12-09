import sys
import pandas as pd
from typing import Tuple
from pandas import DataFrame

from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.entity.config_entity import DataValidationConfig

from src.exception import CustomerException
from src.logger import logging
from src.utils.main_utils import MainUtils


class DataValidation:

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
    ):

        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config

        self.utils = MainUtils()

        self._schema_config = self.utils.read_schema_config_file()

    def validate_schema_columns(self, dataframe: DataFrame) -> bool:
        """
        Validates whether the dataframe contains all expected columns.
        """

        try:

            expected_columns = set(self._schema_config["columns"])
            actual_columns = set(dataframe.columns)

            status = actual_columns == expected_columns

            logging.info(f"Schema validation status: {status}")

            if not status:
                missing_columns = expected_columns - actual_columns
                extra_columns = actual_columns - expected_columns

                logging.warning(f"Missing columns: {missing_columns}")
                logging.warning(f"Extra columns: {extra_columns}")

            return status

        except Exception as e:
            raise CustomerException(e, sys) from e

    def validate_dataset_schema_columns(
        self,
        train_set: DataFrame,
        test_set: DataFrame
    ) -> Tuple[bool, bool]:

        """
        Validates schema columns for both training and testing datasets.
        """

        logging.info("Entered validate_dataset_schema_columns method")

        try:

            train_schema_status = self.validate_schema_columns(train_set)

            logging.info(
                f"Training dataset schema validation: {train_schema_status}"
            )

            test_schema_status = self.validate_schema_columns(test_set)

            logging.info(
                f"Testing dataset schema validation: {test_schema_status}"
            )

            return train_schema_status, test_schema_status

        except Exception as e:
            raise CustomerException(e, sys) from e

    @staticmethod
    def read_data(file_path) -> DataFrame:

        """
        Reads the CSV dataset from the given file path.
        """

        try:

            dataframe = pd.read_csv(file_path)

            logging.info(f"Dataset loaded successfully from: {file_path}")

            return dataframe

        except Exception as e:
            raise CustomerException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:

        """
        Initiates the data validation process.

        Steps:
        1. Read training and testing datasets.
        2. Validate schema columns.
        3. Generate DataValidationArtifact.
        """

        logging.info("Entered initiate_data_validation method")

        try:

            logging.info("Starting data validation")

            # Reading training and testing datasets

            train_df = DataValidation.read_data(
                file_path=self.data_ingestion_artifact.trained_file_path
            )

            test_df = DataValidation.read_data(
                file_path=self.data_ingestion_artifact.test_file_path
            )

            # Validating schema columns

            (
                schema_train_col_status,
                schema_test_col_status
            ) = self.validate_dataset_schema_columns(
                train_set=train_df,
                test_set=test_df
            )

            logging.info(
                f"Training schema status: {schema_train_col_status}"
            )

            logging.info(
                f"Testing schema status: {schema_test_col_status}"
            )

            # Final validation status

            validation_status = (
                schema_train_col_status and schema_test_col_status
            )

            if validation_status:

                logging.info("Data validation completed successfully")

            else:

                logging.warning("Data validation failed")

            # Creating DataValidationArtifact

            data_validation_artifact = DataValidationArtifact(

                validation_status=validation_status,

                valid_train_file_path=(
                    self.data_ingestion_artifact.trained_file_path
                    if schema_train_col_status else None
                ),

                valid_test_file_path=(
                    self.data_ingestion_artifact.test_file_path
                    if schema_test_col_status else None
                ),

                invalid_train_file_path=(
                    None if schema_train_col_status
                    else self.data_validation_config.invalid_train_file_path
                ),

                invalid_test_file_path=(
                    None if schema_test_col_status
                    else self.data_validation_config.invalid_test_file_path
                ),

                drift_report_file_path=None
            )

            return data_validation_artifact

        except Exception as e:

            raise CustomerException(e, sys) from e