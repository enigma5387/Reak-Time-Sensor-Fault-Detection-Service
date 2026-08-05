import os
import sys
import pandas as pd
from scipy.stats import ks_2samp
from sensor.constant.training_pipeline import TARGET_COLUMN
from sensor.entity.config_entity import DataValidationConfig
from sensor.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.utils.main_utils import write_yaml_file

class DataValidation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact, data_validation_config: DataValidationConfig):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
        except Exception as e:
            raise SensorException(e, sys)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            # Simple column count check
            status = len(dataframe.columns) > 1
            logging.info(f"Is number of columns valid: {status}")
            return status
        except Exception as e:
            raise SensorException(e, sys)

    def is_numerical_column_exist(self, dataframe: pd.DataFrame) -> bool:
        try:
            numerical_columns = dataframe.select_dtypes(include=['number']).columns
            status = len(numerical_columns) > 0
            logging.info(f"Is numerical column existing: {status}")
            return status
        except Exception as e:
            raise SensorException(e, sys)

    def detect_dataset_drift(self, base_df: pd.DataFrame, current_df: pd.DataFrame, threshold=0.05) -> bool:
        try:
            status = True
            report = {}
            for column in base_df.columns:
                if column == TARGET_COLUMN:
                    continue
                d1 = base_df[column].dropna()
                d2 = current_df[column].dropna()
                if len(d1) > 0 and len(d2) > 0:
                    is_same_dist = ks_2samp(d1, d2)
                    if threshold <= is_same_dist.pvalue:
                        is_found = False
                    else:
                        is_found = True
                        status = False
                    report.update({
                        column: {
                            "p_value": float(is_same_dist.pvalue),
                            "drift_status": is_found
                        }
                    })

            drift_report_file_path = self.data_validation_config.drift_report_file_path
            write_yaml_file(file_path=drift_report_file_path, content=report, replace=True)
            return status
        except Exception as e:
            raise SensorException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            train_df = pd.read_csv(self.data_ingestion_artifact.trained_file_path)
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)

            status = self.validate_number_of_columns(dataframe=train_df)
            if not status:
                raise Exception("Train dataframe does not contain valid columns.")

            status = self.validate_number_of_columns(dataframe=test_df)
            if not status:
                raise Exception("Test dataframe does not contain valid columns.")

            drift_status = self.detect_dataset_drift(base_df=train_df, current_df=test_df)

            valid_train_dir = os.path.dirname(self.data_validation_config.valid_train_file_path)
            os.makedirs(valid_train_dir, exist_ok=True)
            train_df.to_csv(self.data_validation_config.valid_train_file_path, index=False)
            test_df.to_csv(self.data_validation_config.valid_test_file_path, index=False)

            data_validation_artifact = DataValidationArtifact(
                validation_status=drift_status,
                valid_train_file_path=self.data_validation_config.valid_train_file_path,
                valid_test_file_path=self.data_validation_config.valid_test_file_path,
                invalid_train_file_path=self.data_validation_config.invalid_train_file_path,
                invalid_test_file_path=self.data_validation_config.invalid_test_file_path,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )
            return data_validation_artifact
        except Exception as e:
            raise SensorException(e, sys)
