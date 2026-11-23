"""Exemple de test unitaire : sauvegarde / chargement d'un modèle."""

import os

from sklearn.tree import DecisionTreeClassifier

from model_pipeline import save_model, load_model


def test_save_load_model():
    model = DecisionTreeClassifier(max_depth=2).fit([[0], [1], [0], [1]], [0, 1, 0, 1])
    save_model(model, "test_model.joblib")
    assert os.path.exists("test_model.joblib")
    loaded = load_model("test_model.joblib")
    assert loaded.predict([[1]])[0] == 1
    os.remove("test_model.joblib")
