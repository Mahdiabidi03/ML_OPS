"""main.py : fonctions d'exécution du pipeline + arguments CLI."""

import sys

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "diabetic_data.csv"
MODEL_PATH = "model.joblib"


def prepare():
    return prepare_data(DATA_PATH)


def train(X_train, y_train):
    return train_model(X_train, y_train)


def save(model):
    save_model(model, MODEL_PATH)


def load():
    return load_model(MODEL_PATH)


def evaluate(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python main.py [prepare | train | evaluate | all]")
        sys.exit(1)

    action = sys.argv[1]

    if action == "prepare":
        prepare()
    elif action == "train":
        X_train, X_test, y_train, y_test = prepare()
        save(train(X_train, y_train))
    elif action == "evaluate":
        X_train, X_test, y_train, y_test = prepare()
        evaluate(load(), X_test, y_test)
    elif action == "all":
        X_train, X_test, y_train, y_test = prepare()
        model = train(X_train, y_train)
        save(model)
        evaluate(model, X_test, y_test)
    else:
        print("Argument inconnu :", action)
