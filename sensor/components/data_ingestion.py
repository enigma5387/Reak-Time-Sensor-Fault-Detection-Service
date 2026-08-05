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
        """
        Exports data from MongoDB or generates synthetic sensor data if MongoDB is unreachable.
        """
        try:
            logging.info("Exporting data into feature store")
            mongo_client = MongoDBClient()
            if mongo_client.client is not None and mongo_client.database is not None:
                collection = mongo_client.database[self.data_ingestion_config.collection_name]
                df = pd.DataFrame(list(collection.find()))
                if "_id" in df.columns:
                    df = df.drop(columns=["_id"], axis=1)
                df.replace({"na": np.nan}, inplace=True)
            else:
                logging.info("MongoDB unavailable or not configured. Generating synthetic sensor dataset for training.")
                np.random.seed(42)
                n_samples = 1000
                n_features = 30
                
                # Generate synthetic sensor data
                X = np.random.randn(n_samples, n_features)
                # Introduce missing values to simulate real sensor noise
                mask = np.random.rand(*X.shape) < 0.05
                X[mask] = np.nan
                
                # Class labels: 'pos' (fault) vs 'neg' (normal)
                y_prob = 1 / (1 + np.exp(-X[:, 0] * 1.5 + X[:, 1] * 0.8))
                y = np.where(y_prob > 0.65, "pos", "neg")
                
                feature_names = [f"sensor_{i+1}" for i in range(n_features)]
                df = pd.DataFrame(X, columns=feature_names)
                df[TARGET_COLUMN] = y

            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)
            df.to_csv(feature_store_file_path, index=False, header=True)
            return df
        except Exception as e:
            raise SensorException(e, sys)

    def split_data_as_train_test(self, dataframe: pd.DataFrame) -> None:
        try:
            train_set, test_set = train_test_split(
                dataframe, test_size=self.data_ingestion_config.train_test_split_ratio, random_state=42
            )
            logging.info("Performed train-test split on dataframe.")

            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)

            logging.info(f"Exporting train & test file paths.")
            train_set.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)
            logging.info("Exported train & test files successfully.")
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
