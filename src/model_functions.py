from matplotlib import pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_auc_score, confusion_matrix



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

def calculate_business_cost(y_true, y_pred, cost_fn=10, cost_fp=1):
    """
    Calcule le coût métier basé sur les faux négatifs et faux positifs.
    
    Args:
        y_true: Vraies étiquettes
        y_pred: Prédictions (classes 0 ou 1)
        cost_fn: Coût relatif d'un faux négatif (défaut: 10)
        cost_fp: Coût relatif d'un faux positif (défaut: 1)
    
    Returns:
        Coût total métier (score sans unité)
    """
    # Récupération des valeurs de la matrice de confusion
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # Calcul de la pénalité totale
    penalite_totale = (fp * cost_fp) + (fn * cost_fn)

    # Normalisation : pénalité moyenne par dossier
    total_dossiers = tn + fp + fn + tp
    score_proportionnel = penalite_totale / total_dossiers
    
    return score_proportionnel

def evaluate_and_update_scores(
    model,
    X,
    y,
    model_name="Classification Model",
    cost_fn=10,
    cost_fp=1,
    display_plot=True,
    cv_scores_dict=None
):
    """
    Crée et retourne un nouveau dictionnaire de scores.
    
    Returns:
        tuple: (results_dict, predictions_dict)
    """
    
    scores_dict = cv_scores_dict.copy() if cv_scores_dict else {}
    
    # Generate predictions
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Update scores dictionary
    scores_dict.update({
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "manual_auc_roc": roc_auc_score(y, y_pred_proba),
        "business_cost": calculate_business_cost(y, y_pred, cost_fn, cost_fp),
        "cost_fn_weight": cost_fn,
        "cost_fp_weight": cost_fp
    })
    
    # Display results
    if display_plot:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.show()
    
    print(f"\n{'='*60}")
    print(f"{model_name} - Métriques")
    print(f"{'='*60}")
    print(f"AUC-ROC: {scores_dict['manual_auc_roc']:.4f}")
    print(f"Business Cost: {scores_dict['business_cost']:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    predictions = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }
    
    return scores_dict, predictions