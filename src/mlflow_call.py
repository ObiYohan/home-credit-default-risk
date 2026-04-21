import mlflow
import mlflow.sklearn
from numpy import ndarray
import pandas as pd
from mlflow_config import setup_mlflow
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Configuration MLflow
setup_mlflow()

def call_mlflow_start_run(app_train, 
                          app_test, 
                          scores_dict,  
                          logisticReg_model,
                          confusion_matrix=ndarray):
    
    """
    Log model and metrics to MLflow.
    
    Args:
        app_train: Training dataframe
        app_test: Testing dataframe
        scores_dict: Dictionary of cross-validation scores
        model: Trained model
        cm: Confusion matrix
    """
    
    train_labels = app_train['TARGET']

    # Drop the target from the training data
    if 'TARGET' in app_train:
        train = app_train.drop(columns = ['TARGET'])
    else:
        train = app_train.copy()
        
    # Feature names
    features = list(train.columns)

    with mlflow.start_run(run_name="LogisticRegression_test") as run:
            
            mlflow.log_param("features", features)

            # Decompose confusion matrix
            tn, fp, fn, tp = confusion_matrix.ravel()
            mlflow.log_metric("true_negatives", tn)
            mlflow.log_metric("false_positives", fp)
            mlflow.log_metric("false_negatives", fn)
            mlflow.log_metric("true_positives", tp)


            for metric, value in scores_dict.items():
                mlflow.log_metric(metric, value)

            mlflow.sklearn.log_model(logisticReg_model, "logistic_regression_model")

            mlflow.sklearn.autolog()

            # Log le dataset d'entraînement
            train_dataset = mlflow.data.from_pandas(
                app_train,
                source="application_train_processed.csv",
                name="training_data"
            )
            mlflow.log_input(train_dataset, context="training")
            
            # Log le dataset de test
            test_dataset = mlflow.data.from_pandas(
                app_test,
                source="application_test_processed.csv", 
                name="test_data"
            )
            mlflow.log_input(test_dataset, context="testing")