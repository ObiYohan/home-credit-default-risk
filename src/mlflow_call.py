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
                          model,
                          cm,
                          model_name="classification_model",
                          run_name=None,
                          description="My model run",
                          model_params=None
                          ):
    
    """
    Log model and metrics to MLflow (compatible with any classification model).
    
    Args:
        app_train: Training dataframe
        app_test: Testing dataframe
        scores_dict: Dictionary of cross-validation scores
        model: Trained model (any scikit-learn compatible classifier)
        cm: Confusion matrix
        model_name: Name for the logged model artifact (default: "classification_model")
        run_name: Name of the MLflow run (default: auto-generated from model type)
        description: Description of the run
        model_params: Optional dict of model parameters to log
    """
    
    train_labels = app_train['TARGET']

    # Drop the target from the training data
    if 'TARGET' in app_train:
        train = app_train.drop(columns=['TARGET'])
    else:
        train = app_train.copy()
        
    # Feature names
    features = list(train.columns)
    
    # Auto-generate run name from model type if not provided
    if run_name is None:
        run_name = f"{type(model).__name__}_run"

    with mlflow.start_run(run_name=run_name, 
                          description=description) as run:
            
            # Log model type
            mlflow.log_param("model_type", type(model).__name__)

            # Log features in batches instead of all at once
            log_features_in_batches(features, batch_size=100)
            
            # Log model hyperparameters
            if model_params is None:
                model_params = model.get_params()
            
            for param_name, param_value in model_params.items():
                # Convert non-serializable values to strings
                if isinstance(param_value, (int, float, str, bool, type(None))):
                    mlflow.log_param(param_name, param_value)
                else:
                    mlflow.log_param(param_name, str(param_value))

            # Log cross-validation metrics
            for metric, value in scores_dict.items():
                mlflow.log_metric(metric, value)

            # Determine serialization format based on model type
            model_type_name = type(model).__name__
            
            # Use pickle for XGBoost and LightGBM (they have their own safe serialization)
            # Use skops for pure scikit-learn models
            if 'XGB' in model_type_name or 'LGBM' in model_type_name or 'LightGBM' in model_type_name:
                # XGBoost and LightGBM have their own safe serialization methods
                mlflow.sklearn.log_model(
                    model, 
                    name=model_name,
                    serialization_format="pickle"
                )
            else:
                # Pure scikit-learn models: use skops
                mlflow.sklearn.log_model(
                    model, 
                    name=model_name,
                    serialization_format="skops"
                )
            
            # Create and log confusion matrix
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
            disp.plot(cmap='Blues')
            plt.title(f'Confusion Matrix - {type(model).__name__}')
            
            mlflow.log_figure(disp.figure_, "confusion_matrix.png")
            plt.close()

            # Log datasets
            train_dataset = mlflow.data.from_pandas(
                app_train,
                source="application_train_processed.csv",
                name="training_data"
            )
            mlflow.log_input(train_dataset, context="training")
            
            test_dataset = mlflow.data.from_pandas(
                app_test,
                source="application_test_processed.csv", 
                name="test_data"
            )
            mlflow.log_input(test_dataset, context="testing")
            
            return run.info.run_id
    
def log_features_in_batches(features, batch_size=100):
    """
    Log features in batches to avoid MLflow's 6000 character limit.
    
    Args:
        features: List of feature names
        batch_size: Number of features per batch (default: 100)
    """
    total_features = len(features)
    num_batches = (total_features + batch_size - 1) // batch_size
    
    # Log total number of features
    mlflow.log_param("total_features", total_features)
    mlflow.log_param("num_feature_batches", num_batches)
    
    # Log features in batches
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, total_features)
        batch_features = features[start_idx:end_idx]
        
        mlflow.log_param(f"features_batch_{i+1}", batch_features)