import sys
import os
import numpy as np
import pandas as pd
import yaml
import dill
from sensor.exception import SensorException
from sensor.logger import logging
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

def read_yaml_file(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise SensorException(e, sys)

def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        if replace:
            if os.path.exists(file_path):
                os.remove(file_path)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w") as file:
            yaml.dump(content, file)
    except Exception as e:
        raise SensorException(e, sys)

def save_numpy_array_data(file_path: str, array: np.array):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise SensorException(e, sys)

def load_numpy_array_data(file_path: str) -> np.array:
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise SensorException(e, sys)

def save_object(file_path: str, obj: object) -> None:
    try:
        logging.info("Entered the save_object method of MainUtils class")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        logging.info("Exited the save_object method of MainUtils class")
    except Exception as e:
        raise SensorException(e, sys)

def load_object(file_path: str) -> object:
    try:
        if not os.path.exists(file_path):
            raise Exception(f"The file: {file_path} does not exist")
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise SensorException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models: dict) -> dict:
    try:
        report = {}
        for model_name, model in models.items():
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            test_model_f1_score = f1_score(y_test, y_test_pred, zero_division=0)
            test_model_precision = precision_score(y_test, y_test_pred, zero_division=0)
            test_model_recall = recall_score(y_test, y_test_pred, zero_division=0)
            test_model_accuracy = accuracy_score(y_test, y_test_pred)

            report[model_name] = {
                "f1_score": test_model_f1_score,
                "precision": test_model_precision,
                "recall": test_model_recall,
                "accuracy": test_model_accuracy,
                "model_object": model
            }
        return report
    except Exception as e:
        raise SensorException(e, sys)
