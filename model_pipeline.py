"""
model_pipeline.py
Pipeline ML modulaire (arbre de décision) : prédiction de la réadmission hospitalière (diabetic_data.csv).
Code extrait et regroupé à partir du notebook PROJET_ML.ipynb.
"""

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
# Configuration MLflow
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "readmission_diabete"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def init_mlflow():
    """Sélectionne l'expérience MLflow (appelée au moment d'utiliser MLflow)."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ----------------------------------------------------------------------
# Constantes issues du notebook
# ----------------------------------------------------------------------
CODES_DECES = [11, 19, 20, 21]
CORRESPONDANCE_AGE = {
    "[0-10)": 0,
    "[10-20)": 1,
    "[20-30)": 2,
    "[30-40)": 3,
    "[40-50)": 4,
    "[50-60)": 5,
    "[60-70)": 6,
    "[70-80)": 7,
    "[80-90)": 8,
    "[90-100)": 9,
}
CORRESPONDANCE_MED = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}
COLONNES_MED = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]


# ----------------------------------------------------------------------
# Fonctions utilitaires de regroupement des codes ICD-9
# ----------------------------------------------------------------------
def convert_icd(code):
    """Regroupement grossier d'un code ICD-9 (colonnes diag_X_cat)."""
    if code == "?" or pd.isna(code) or str(code).strip() == "Inconnu":
        return "Inconnu"
    if str(code).startswith("V") or str(code).startswith("E"):
        return "Autre"
    try:
        val = float(code)
    except ValueError:
        return "Autre"
    if (390 <= val <= 459) or val == 785:
        return "Circulatoire"
    if (460 <= val <= 519) or val == 786:
        return "Respiratoire"
    if (520 <= val <= 579) or val == 787:
        return "Digestif"
    if int(val) == 250:
        return "Diabete"
    if 800 <= val <= 999:
        return "Traumatisme"
    if 710 <= val <= 739:
        return "Musculo_squelettique"
    if (580 <= val <= 629) or val == 788:
        return "Genito_urinaire"
    if 140 <= val <= 239:
        return "Tumeurs"
    return "Autre"


def regrouper_diagnostic(code):
    """Regroupe un code ICD-9 en famille médicale (granularité fine)."""
    code = str(code).strip()
    if code == "Inconnu":
        return "Inconnu"
    if code.startswith("V"):
        return "Facteur_sante"
    if code.startswith("E"):
        return "Cause_externe"
    try:
        num = float(code)
    except ValueError:
        return "Autre"
    if 1 <= num <= 139:
        return "Infectieux"
    if 140 <= num <= 239:
        return "Tumeurs"
    if 240 <= num <= 279:
        return "Endocrinien"
    if 280 <= num <= 289:
        return "Sanguin"
    if 290 <= num <= 319:
        return "Troubles_mentaux"
    if 320 <= num <= 389:
        return "Systeme_nerveux"
    if 390 <= num <= 459:
        return "Circulatoire"
    if 460 <= num <= 519:
        return "Respiratoire"
    if 520 <= num <= 579:
        return "Digestif"
    if 580 <= num <= 629:
        return "Genito_urinaire"
    if 630 <= num <= 679:
        return "Grossesse"
    if 680 <= num <= 709:
        return "Peau"
    if 710 <= num <= 739:
        return "Musculo_squelettique"
    if 740 <= num <= 759:
        return "Congenital"
    if 760 <= num <= 799:
        return "Perinatal_Symptomes"
    if 800 <= num <= 999:
        return "Traumatisme"
    return "Autre"


# ----------------------------------------------------------------------
# 1. PREPARATION DES DONNEES
# ----------------------------------------------------------------------
def clean_data(df):
    """Nettoyage du DataFrame brut (suppression colonnes, valeurs manquantes, décès)."""
    df = df.copy()
    df = df.drop(columns=["weight", "payer_code"], errors="ignore")

    df["max_glu_serum"] = df["max_glu_serum"].fillna("Non_teste")
    df["A1Cresult"] = df["A1Cresult"].fillna("Non_teste")

    df["gender"] = df["gender"].replace("Unknown/Invalid", "Female")
    for col in ["race", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].replace("?", "Inconnu")

    # Exclusion des séjours terminés par un décès
    df = df[~df["discharge_disposition_id"].isin(CODES_DECES)].copy()
    return df


def engineer_features(df):
    """Création de nouvelles variables (ratios, indicateurs, catégories ICD)."""
    df = df.copy()
    df["patient_stay_count"] = df["patient_nbr"].map(df["patient_nbr"].value_counts())
    df["total_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )
    df["has_inpatient"] = (df["number_inpatient"] > 0).astype(int)
    df["has_emergency"] = (df["number_emergency"] > 0).astype(int)
    df["lab_per_day"] = df["num_lab_procedures"] / (df["time_in_hospital"] + 1e-5)
    df["meds_per_day"] = df["num_medications"] / (df["time_in_hospital"] + 1e-5)
    df["procedures_per_day"] = df["num_procedures"] / (df["time_in_hospital"] + 1e-5)
    df["num_changes"] = (df["change"] == "Ch").astype(int)
    df["high_inpatient"] = (df["number_inpatient"] >= 2).astype(int)

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col + "_cat"] = df[col].apply(convert_icd)

    # Identifiants non explicatifs
    return df.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")


def encode_features(df):
    """Sépare X / y puis encode (ordinal, binaire, regroupement, One-Hot)."""
    X = df.drop(columns=["readmitted"]).copy()

    # Cible binaire : 0 = NO, 1 = >30 ou <30
    y = df["readmitted"].map({"NO": 0, ">30": 1, "<30": 1})
    if y.isna().any():
        raise ValueError(
            f"Valeurs non reconnues dans readmitted : {df['readmitted'][y.isna()].unique()}"
        )

    X["age"] = X["age"].map(CORRESPONDANCE_AGE)
    X["gender"] = X["gender"].map({"Female": 0, "Male": 1})
    X["change"] = X["change"].map({"No": 0, "Ch": 1})
    X["diabetesMed"] = X["diabetesMed"].map({"No": 0, "Yes": 1})

    for col in [c for c in COLONNES_MED if c in X.columns]:
        X[col] = X[col].map(CORRESPONDANCE_MED)

    for col in ["diag_1", "diag_2", "diag_3"]:
        X[col] = X[col].apply(regrouper_diagnostic)

    # Modalités rares de medical_specialty (< 0,5 %)
    seuil = int(len(X) * 0.005)
    freq = X["medical_specialty"].value_counts()
    rares = freq[freq < seuil].index
    X["medical_specialty"] = X["medical_specialty"].replace(
        list(rares), "Autre_specialite"
    )

    colonnes_nominales = X.select_dtypes(include="object").columns.tolist()
    X = pd.get_dummies(X, columns=colonnes_nominales, dtype=float)
    return X, y


def prepare_data(csv_path="diabetic_data.csv", test_size=0.20):
    """
    Charge le CSV, nettoie, crée les features, encode et sépare train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
    Returns:
        X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)
    print(f"Jeu de données chargé : {df.shape[0]} séjours, {df.shape[1]} variables")

    df = clean_data(df)
    df = engineer_features(df)
    X, y = encode_features(df)

    assert X.isna().sum().sum() == 0, "Valeurs manquantes restantes dans X"
    print(f"X : {X.shape} | y : {y.shape} | taux de réadmission : {y.mean():.2%}")

    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


# ----------------------------------------------------------------------
# 2. ENTRAINEMENT
# ----------------------------------------------------------------------
def train_model(X_train, y_train):
    """
    Entraîne un arbre de décision avec GridSearchCV (cellule 145 du notebook).

    Returns:
        DecisionTreeClassifier : meilleur modèle trouvé.
    """
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    param_grid = {"max_depth": [5, 8, 12, 15], "min_samples_leaf": [2, 5, 10]}
    grid = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=skf,
        scoring="f1_macro",
    )
    init_mlflow()
    with mlflow.start_run(run_name="entrainement"):
        grid.fit(X_train, y_train)
        mlflow.log_params(grid.best_params_)
        mlflow.log_param("model_type", "DecisionTreeClassifier")
        mlflow.log_metric("cv_f1_macro", grid.best_score_)
        mlflow.sklearn.log_model(
            grid.best_estimator_, "model", serialization_format="cloudpickle"
        )
    print(f"Meilleurs paramètres : {grid.best_params_}")
    return grid.best_estimator_


# ----------------------------------------------------------------------
# 3. EVALUATION
# ----------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    """Calcule et affiche accuracy, précision, rappel, F1, matrice de confusion."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    init_mlflow()
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics(metrics)
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Non réadmis (0)", "Réadmis (1)"],
            zero_division=0,
        )
    )
    return metrics


# ----------------------------------------------------------------------
# 4. SAUVEGARDE / CHARGEMENT
# ----------------------------------------------------------------------
def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    init_mlflow()
    with mlflow.start_run(run_name="sauvegarde"):
        mlflow.log_artifact(path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model


# ----------------------------------------------------------------------
# 5. PREDICTION
# ----------------------------------------------------------------------
def predict(model, features):
    """
    Prédit la réadmission pour un patient.

    Args:
        model: modèle entraîné (arbre de décision).
        features (dict): {nom_variable: valeur}. Les variables absentes valent 0.
    Returns:
        (classe, probabilité de réadmission) avec classe 0 = non réadmis, 1 = réadmis.
    """
    colonnes = list(model.feature_names_in_)
    inconnues = [c for c in features if c not in colonnes]
    if inconnues:
        raise ValueError(f"Variables inconnues : {inconnues}")
    df = pd.DataFrame([features]).reindex(columns=colonnes, fill_value=0)
    classe = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1])
    return classe, proba
