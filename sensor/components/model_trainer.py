import sys
import os
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sensor.entity.config_entity import ModelTrainerConfig
from sensor.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact, ClassificationMetricArtifact
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.utils.main_utils import load_numpy_array_data, load_object, save_object, evaluate_models

class SensorModel:
    def __init__(self, preprocessor, trained_model_object):
        self.preprocessor = preprocessor
        self.trained_model_object = trained_model_object

    def predict(self, x):
        try:
            transformed_feature = self.preprocessor.transform(x)
            return self.trained_model_object.predict(transformed_feature)
        except Exception as e:
            raise SensorException(e, sys)

class ModelTrainer:
    def __init__(self, model_trainer_config: ModelTrainerConfig, data_transformation_artifact: DataTransformationArtifact):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise SensorException(e, sys)

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_file_path = self.data_transformation_artifact.transformed_train_file_path
            test_file_path = self.data_transformation_artifact.transformed_test_file_path

            train_array = load_numpy_array_data(train_file_path)
            test_array = load_numpy_array_data(test_file_path)

            x_train, y_train = train_array[:, :-1], train_array[:, -1]
            x_test, y_test = test_array[:, :-1], test_array[:, -1]

            models = {
                "XGBClassifier": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
                "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42)
            }

            model_report = evaluate_models(X_train=x_train, y_train=y_train, X_test=x_test, y_test=y_test, models=models)
            
            # Select best model based on f1_score
            best_model_name = max(model_report, key=lambda x: model_report[x]["f1_score"])
            best_model_details = model_report[best_model_name]
            best_model = best_model_details["model_object"]

            logging.info(f"Best model found: {best_model_name} with F1 score: {best_model_details['f1_score']}")

            if best_model_details["f1_score"] < self.model_trainer_config.expected_accuracy:
                logging.warning("Best model score is lower than expected threshold.")

            preprocessor = load_object(file_path=self.data_transformation_artifact.transformed_object_file_path)
            sensor_model = SensorModel(preprocessor=preprocessor, trained_model_object=best_model)

            save_object(self.model_trainer_config.trained_model_file_path, obj=sensor_model)

            metric_artifact = ClassificationMetricArtifact(
                f1_score=best_model_details["f1_score"],
                precision_score=best_model_details["precision"],
                recall_score=best_model_details["recall"]
            )

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact
            )
            return model_trainer_artifact
        except Exception as e:
            raise SensorException(e, sys)
