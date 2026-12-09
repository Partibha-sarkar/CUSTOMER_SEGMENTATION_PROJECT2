import os, sys
import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PowerTransformer

from src.exception import CustomException
from src.logger import logging
from src.entity.config_entity import DataTransformationConfig, SimpleImputerConfig
from src.entity.artifact_entity import DataTransformationArtifact, DataIngestionArtifact, DataValidationArtifact
from src.components.data_cluster import CreateClusters
from src.constant.training_pipeline import TARGET_COLUMN
from src.utils.main_utils import MainUtils


class DataTransformation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact, data_validation_artifact: DataValidationArtifact, data_tranasformation_config: DataTransformationConfig):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_artifact = data_validation_artifact
        self.data_transformation_config = data_tranasformation_config
        self.imputer_config = SimpleImputerConfig()
        self.utils = MainUtils()

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e: 
            raise CustomException(e, sys) from e

    def get_new_features(self, train_set: DataFrame, test_set: DataFrame):
        try:
            today = pd.Timestamp.today().normalize()
            datasets = []
            education = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
            marital = {"Married": 1, "Together": 1, "Absurd": 0, "Widow": 0, "YOLO": 0, "Divorced": 0, "Single": 0, "Alone": 0}

            for dataset in [train_set.copy(), test_set.copy()]:
                dataset["Age"] = today.year - dataset["Year_Birth"]
                dataset["Education"] = dataset["Education"].map(education)
                dataset["Marital_Status"] = dataset["Marital_Status"].map(marital)
                dataset["Child_Number"] = dataset["Kidhome"] + dataset["Teenhome"]
                dataset["Total_Spent"] = dataset[["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]].sum(axis=1)
                dataset["Total_Promo"] = dataset[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1)
                dataset["Dt_Customer"] = pd.to_datetime(dataset["Dt_Customer"], dayfirst=True, errors="coerce")
                dataset["Days_As_Customer"] = (today - dataset["Dt_Customer"]).dt.days
                dataset["Offers_Responded_To"] = dataset[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "Response"]].sum(axis=1)
                dataset["Parental_Status"] = np.where(dataset["Child_Number"] > 0, 1, 0)
                dataset.drop(columns=["Year_Birth", "Kidhome", "Teenhome"], inplace=True)
                dataset.rename(columns={"MntWines": "Wines", "MntFruits": "Fruits", "MntMeatProducts": "Meat", "MntFishProducts": "Fish", "MntSweetProducts": "Sweets", "MntGoldProds": "Gold", "NumWebPurchases": "Web", "NumCatalogPurchases": "Catalog", "NumStorePurchases": "Store", "NumDealsPurchases": "Discount_Purchases"}, inplace=True)

                features = [
                                "Age",
                                "Education",
                                "Parental_Status",
                                "Child_Number",
                                "Income",
                                "Days_As_Customer",
                                "Recency",
                                "Web",
                                "Catalog",
                                "Store",
                                "Discount_Purchases",
                                "Total_Promo",
                                "NumWebVisitsMonth",
                                "Marital_Status",
                                "Wines",
                                "Fruits",
                                "Meat",
                                "Fish",
                                "Sweets",
                                "Gold",
                                "Total_Spent"
                            ]
                datasets.append(dataset[features])

            logging.info("New features created successfully")
            return datasets[0], datasets[1]

        except Exception as e: raise CustomException(e, sys) from e

    def transform_data(self, train_set: DataFrame, test_set: DataFrame):
        try:
            train_set['Education'] = train_set['Education'].astype(int)
            train_set['Marital_Status'] = train_set["Marital_Status"].astype(int)
            outlier_features = ["Wines", "Fruits", "Meat", "Fish", "Sweets", "Gold", "Age", "Total_Spent"]
            numeric_features = [col for col in train_set.columns if col not in outlier_features]

            numeric_pipeline = Pipeline([("Imputer", SimpleImputer(**self.imputer_config.__dict__)), ("StandardScaler", StandardScaler())])
            outlier_pipeline = Pipeline([("Imputer", SimpleImputer(**self.imputer_config.__dict__)), ("transformer", PowerTransformer(standardize=True))])

            preprocessor = ColumnTransformer([("numeric pipeline", numeric_pipeline, numeric_features), ("outlier pipeline", outlier_pipeline, outlier_features)])
            train_array = preprocessor.fit_transform(train_set)
            test_array = preprocessor.transform(test_set)

            columns = numeric_features + outlier_features
            train_df = pd.DataFrame(train_array, columns=columns)
            test_df = pd.DataFrame(test_array, columns=columns)

            os.makedirs(os.path.dirname(self.data_transformation_config.transformed_object_file_path), exist_ok=True)
            self.utils.save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            logging.info("Preprocessor saved successfully")
            return train_df, test_df

        except Exception as e: raise CustomerException(e, sys) from e

    def initiate_data_transformation(self):
        try:
            if not self.data_validation_artifact.validation_status: raise CustomerException("Data Validation Failed.")

            train_set = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_set = self.read_data(self.data_ingestion_artifact.test_file_path)
            train_set, test_set = self.get_new_features(train_set, test_set)
            train_set, test_set = self.transform_data(train_set, test_set)

            cluster_creator = CreateClusters()
            train_set = cluster_creator.fit_transform(train_set)
            test_set = cluster_creator.transform(test_set)

            X_train, y_train = train_set.drop(columns=[TARGET_COLUMN]), train_set[TARGET_COLUMN]
            X_test, y_test = test_set.drop(columns=[TARGET_COLUMN]), test_set[TARGET_COLUMN]

            train_arr = np.c_[np.array(X_train), np.array(y_train)]
            test_arr = np.c_[np.array(X_test), np.array(y_test)]

            self.utils.save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, array=train_arr)
            self.utils.save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, array=test_arr)

            return DataTransformationArtifact(transformed_object_file_path=self.data_transformation_config.transformed_object_file_path, transformed_train_file_path=self.data_transformation_config.transformed_train_file_path, transformed_test_file_path=self.data_transformation_config.transformed_test_file_path)

        except Exception as e: raise CustomException(e, sys) 