"""
Exemple d'utilisation de MLflow pour tracker un modèle
"""
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow_config import setup_mlflow
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import json

# Configuration MLflow
setup_mlflow()

# Définir les chemins de manière robuste
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Charger les données
app_train = pd.read_csv(DATA_DIR / 'application_train_processed.csv')
app_test = pd.read_csv(DATA_DIR / 'application_test_processed.csv')

train_labels = app_train['TARGET']

# Drop the target from the training data
if 'TARGET' in app_train:
    train = app_train.drop(columns = ['TARGET'])
else:
    train = app_train.copy()
    
# Feature names
features = list(train.columns)

# Copy of the testing data
test = app_test.copy()

# Median imputation of missing values
imputer = SimpleImputer(strategy = 'median')

# Scale each feature to 0-1
scaler = MinMaxScaler(feature_range = (0, 1))

# Fit on the training data
imputer.fit(train)

# Transform both training and testing data
train = imputer.transform(train)
test = imputer.transform(app_test)

# Repeat with the scaler
scaler.fit(train)
train = scaler.transform(train)
test = scaler.transform(test)

print('Training data shape: ', train.shape)
print('Testing data shape: ', test.shape)

def perform_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model,
    cross_val_type,
    scoring_metrics: tuple,
    groups=None,
):
    scores = cross_validate(
        model,
        X,
        y,
        cv=cross_val_type,
        return_train_score=True,
        return_estimator=True,
        scoring=scoring_metrics,
        groups=groups,
    )

    scores_dict = {}
    for metric in scoring_metrics:
        scores_dict["average_train_" + metric] = np.mean(scores["train_" + metric])
        scores_dict["train_" + metric + "_std"] = np.std(scores["train_" + metric])
        scores_dict["average_test_" + metric] = np.mean(scores["test_" + metric])
        scores_dict["test_" + metric + "_std"] = np.std(scores["test_" + metric])

    model.fit(X, y)

    return scores, scores_dict, model

with mlflow.start_run(run_name="LogisticRegression_test") as run:
        
        random_state = 42
        
        X = train
        y = train_labels.values

        LogicReg_model = LogisticRegression(
             random_state=random_state, 
             max_iter=1000,
             class_weight='balanced')
        classification_scoring_metrics = ["recall", "precision", "f1", "roc_auc"]

        scores, scores_dict, logisticReg_model = perform_cross_validation(
            X,
            y,
            model=LogicReg_model,
            cross_val_type=StratifiedKFold(),
            scoring_metrics=classification_scoring_metrics,
        )

        # Generate predictions for confusion matrix
        y_pred = logisticReg_model.predict(X)
        
        # Create and log confusion matrix
        cm = confusion_matrix(y, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(cmap='Blues')
        plt.title('Confusion Matrix - Logistic Regression')
        
        # Save and log the figure
        mlflow.log_figure(plt.gcf(), "confusion_matrix.png")
        plt.close()

        mlflow.log_param("features", features)

        for metric, value in scores_dict.items():
            mlflow.log_metric(metric, value)

        # Log detailed cross-validation results as a JSON artifact
        cv_results = {
            metric: {
                'train_scores': scores[f'train_{metric}'].tolist(),
                'test_scores': scores[f'test_{metric}'].tolist()
            }
            for metric in classification_scoring_metrics
        }
        mlflow.log_dict(cv_results, "cross_validation_scores.json")

        model_info = mlflow.sklearn.log_model(logisticReg_model, "logistic_regression_model")

        # Log les paramètres du modèle
        # mlflow.log_model_params(logisticReg_model.get_params(), model_info.model_id)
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