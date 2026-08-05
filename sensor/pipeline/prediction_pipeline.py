import sys
import os
import pandas as pd
from sensor.exception import SensorException
from sensor.logger import logging
from sensor.utils.main_utils import load_object

class SensorPredictor:
    def __init__(self, model_dir="saved_models"):
        try:
            self.model_dir = model_dir
        except Exception as e:
            raise SensorException(e, sys)

    def get_latest_model_path(self):
        try:
            latest_model_path = os.path.join(self.model_dir, "latest", "model.pkl")
            if os.path.exists(latest_model_path):
                return latest_model_path
            
            timestamps = os.listdir(self.model_dir)
            timestamps = [t for t in timestamps if t != "latest" and os.path.isdir(os.path.join(self.model_dir, t))]
            if len(timestamps) == 0:
                return None
            latest_timestamp = max(timestamps)
            return os.path.join(self.model_dir, latest_timestamp, "model.pkl")
        except Exception as e:
            raise SensorException(e, sys)

    def predict(self, df: pd.DataFrame):
        try:
            model_path = self.get_latest_model_path()
            if model_path is None or not os.path.exists(model_path):
                raise Exception("No trained model found. Please run the training pipeline first.")
            model = load_object(file_path=model_path)
            preds = model.predict(df)
            return preds
        except Exception as e:
            raise SensorException(e, sys)
