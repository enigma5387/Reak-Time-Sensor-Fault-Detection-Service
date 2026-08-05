import sys
import os
import pandas as pd
from sensor.entity.config_entity import ModelEvaluationConfig
from sensor.entity.artifact_entity import DataValidationArtifact, ModelTrainerArtifact, ModelEvaluationArtifact
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.constant.training_pipeline import TARGET_COLUMN
from sensor.utils.main_utils import load_object, write_yaml_file

class ModelEvaluation:
    def __init__(self, model_eval_config: ModelEvaluationConfig, data_validation_artifact: DataValidationArtifact, model_trainer_artifact: ModelTrainerArtifact):
        try:
            self.model_eval_config = model_eval_config
            self.data_validation_artifact = data_validation_artifact
            self.model_trainer_artifact = model_trainer_artifact
        except Exception as e:
            raise SensorException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            valid_test_file_path = self.data_validation_artifact.valid_test_file_path
            test_df = pd.read_csv(valid_test_file_path)

            trained_model_path = self.model_trainer_artifact.trained_model_file_path
            trained_model = load_object(file_path=trained_model_path)

            # For initial run, accept trained model as best model
            is_model_accepted = True
            improved_accuracy = 0.0

            model_eval_artifact = ModelEvaluationArtifact(
                is_model_accepted=is_model_accepted,
                improved_accuracy=improved_accuracy,
                best_model_path=trained_model_path,
                trained_model_path=trained_model_path,
                train_model_metric_artifact=self.model_trainer_artifact.metric_artifact,
                best_model_metric_artifact=self.model_trainer_artifact.metric_artifact,
            )

            report = {
                "is_model_accepted": is_model_accepted,
                "trained_model_f1_score": float(self.model_trainer_artifact.metric_artifact.f1_score),
            }
            write_yaml_file(file_path=self.model_eval_config.report_file_path, content=report)

            return model_eval_artifact
        except Exception as e:
            raise SensorException(e, sys)
