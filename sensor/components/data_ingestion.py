import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sensor.entity.config_entity import DataIngestionConfig
from sensor.entity.artifact_entity import DataIngestionArtifact
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.configuration.mongo_db_connection import MongoDBClient
from sensor.constant.training_pipeline import TARGET_COLUMN


class DataIngestion:

    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
            raise SensorException(e, sys)

    def export_data_into_feature_store(self) -> pd.DataFrame:
        try:
            logging.info("Starting data export into feature store")

            mongo_client = MongoDBClient()

            if mongo_client.client is not None and mongo_client.database is not None:
                # fetch from mongodb if connection is available
                collection = mongo_client.database[self.data_ingestion_config.collection_name]
                df = pd.DataFrame(list(collection.find()))

                if "_id" in df.columns:
                    df = df.drop(columns=["_id"], axis=1)

                df.replace({"na": np.nan}, inplace=True)

            else:
                # mongodb not connected so generating synthetic data for now
                # TODO: replace with real dataset when available
                logging.info("MongoDB not connected. Using synthetic sensor data.")

                np.random.seed(42)
                n_samples = 1000
                n_features = 30

                X = np.random.randn(n_samples, n_features)

                # adding some missing values to make it realistic
                mask = np.random.rand(*X.shape) < 0.05
                X[mask] = np.nan

                y_prob = 1 / (1 + np.exp(-X[:, 0] * 1.5 + X[:, 1] * 0.8))
                y = np.where(y_prob > 0.65, "pos", "neg")

                feature_names = [f"sensor_{i+1}" for i in range(n_features)]
                df = pd.DataFrame(X, columns=feature_names)
                df[TARGET_COLUMN] = y

            # save to feature store
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            df.to_csv(feature_store_file_path, index=False, header=True)
            logging.info(f"Data saved to feature store: {feature_store_file_path}")

            return df

        except Exception as e:
            raise SensorException(e, sys)

    def split_data_as_train_test(self, dataframe: pd.DataFrame) -> None:
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42
            )

            logging.info(f"Train size: {len(train_set)}, Test size: {len(test_set)}")

            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)

            train_set.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)

            logging.info("Train and test files saved successfully")

        except Exception as e:
            raise SensorException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            dataframe = self.export_data_into_feature_store()
            self.split_data_as_train_test(dataframe=dataframe)

            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )

            return data_ingestion_artifact

        except Exception as e:
            raise SensorException(e, sys)
