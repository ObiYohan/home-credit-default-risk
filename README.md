# Home Credit – Scoring de risque de défaut

Modèle de scoring crédit qui estime la probabilité de défaut d'un client, à partir du jeu de données Kaggle [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).

## Approche

- **Problème** : classification binaire fortement déséquilibrée (≈ 92 % / 8 %), donc l'accuracy n'est pas pertinente.
- **Métrique métier** : un faux négatif (crédit accordé à un client qui fera défaut) coûte **10 fois plus** qu'un faux positif. Le seuil de décision est optimisé pour minimiser ce coût. L'AUC est suivie en complément.
- **Modèles comparés** : régression logistique, Random Forest, XGBoost, LightGBM, MLP.
- **Optimisation** : hyperparamètres avec Optuna, validation croisée stratifiée.
- **Interprétabilité** : importance des variables (SHAP).
- **Suivi des expériences** : MLflow (backend SQLite).

## Structure

```
src/
├── data preparation.ipynb                  # Nettoyage, encodage, alignement train/test
├── data preparation_with_features.ipynb    # Feature engineering (features polynomiales, métier)
├── home_credit_default_risk_tester.ipynb   # Entraînement, optimisation et comparaison des modèles
├── model_functions.py                      # Validation croisée, coût métier, seuil optimal
├── mlflow_config.py                        # Configuration MLflow
└── mlflow_call.py                          # Log des runs (métriques, modèle, matrice de confusion)
```

## Installation

Prérequis : Python ≥ 3.14 et [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Données

Télécharger les données depuis [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) et placer les fichiers CSV dans `input/`.
Les notebooks de préparation génèrent les jeux traités dans `data/`. Les deux dossiers ne sont pas versionnés.

## Utilisation

1. Exécuter `src/data preparation.ipynb` (puis éventuellement `data preparation_with_features.ipynb`).
2. Exécuter `src/home_credit_default_risk_tester.ipynb`.
3. Consulter les expériences :

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
