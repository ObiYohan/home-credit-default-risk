import mlflow
import mlflow.sklearn
from mlflow_config import setup_mlflow
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Configuration MLflow
setup_mlflow()

def call_mlflow_start_run(app_train, 
                          app_test, 
                          scores_dict,  
                          logisticReg_model,
                          cm,
                          description="My model run"
                        #   tags=["Source code","v1.0"]
                          ):
    
    """
    Log model and metrics to MLflow.    
    Args:
        app_train: Training dataframe
        app_test: Testing dataframe
        scores_dict: Dictionary of cross-validation scores, confusion matrix and cost_metric score
        model: Trained model
        cm: Confusion matrix
        description: Description of the run
        tags: Tags for the run
    """
    
    train_labels = app_train['TARGET']

    # Drop the target from the training data
    if 'TARGET' in app_train:
        train = app_train.drop(columns = ['TARGET'])
    else:
        train = app_train.copy()
        
    # Feature names
    features = list(train.columns)

    with mlflow.start_run(run_name="LogisticRegression_test", 
                          description=description,
                        #   tags=[tags]
                          ) as run:
            
            mlflow.log_param("features", features)

            for metric, value in scores_dict.items():
                mlflow.log_metric(metric, value)

            mlflow.sklearn.log_model(logisticReg_model, "logistic_regression_model")

            mlflow.sklearn.autolog()
            
            # Create and log confusion matrix
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
            disp.plot(cmap='Blues')
            plt.title('Confusion Matrix - Logistic Regression')
            
            # Log the figure directly without saving to disk
            mlflow.log_figure(disp.figure_, "confusion_matrix.png")
            plt.close()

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