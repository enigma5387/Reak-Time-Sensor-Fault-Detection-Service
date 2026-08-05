import pymongo
import os
import sys
from sensor.constant.database import DATABASE_NAME
from sensor.constant.env_variable import MONGO_DB_URL_KEY
from sensor.exception import SensorException
from sensor.logger import logging

class MongoDBClient:
    client = None

    def __init__(self, database_name=DATABASE_NAME) -> None:
        try:
            if MongoDBClient.client is None:
                mongo_db_url = os.getenv(MONGO_DB_URL_KEY)
                if mongo_db_url is None:
                    logging.info(f"Environment variable {MONGO_DB_URL_KEY} is not set. Will fallback to local dataset.")
                    self.client = None
                    self.database = None
                    return
                else:
                    MongoDBClient.client = pymongo.MongoClient(mongo_db_url, serverSelectionTimeoutMS=5000)
            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name
            logging.info("MongoDB Connection Successful.")
        except Exception as e:
            logging.warning(f"MongoDB connection failed: {e}. Fallback enabled.")
            self.client = None
            self.database = None
