# src/utils.py

import os
import sys
import pickle
import numpy as np
import pandas as pd
from src.logger import logging
from src.exception import CustomException
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logging.info(f'Object saved at {file_path}')

    except Exception as e:
        logging.error(f'Error in save_object: {e}')
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, 'rb') as file_obj:
            obj = pickle.load(file_obj)
        logging.info(f'Object loaded from {file_path}')
        return obj

    except Exception as e:
        logging.error(f'Error in load_object: {e}')
        raise CustomException(e, sys)


def evaluate_model(X_train, y_train, X_test, y_test, models):
    """
    Trains multiple models and returns a dictionary of model_name -> R2 score (on test set)
    """
    try:
        report = {}

        for model_name, model in models.items():
            logging.info(f'Training model: {model_name}')
            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)

            logging.info(f'{model_name} -> Train R2: {train_r2:.4f}, Test R2: {test_r2:.4f}')
            report[model_name] = test_r2

        return report

    except Exception as e:
        logging.error('Exception occurred during model evaluation')
        raise CustomException(e, sys)
