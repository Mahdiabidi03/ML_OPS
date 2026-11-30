"""pipeline_prefect.py : pipeline ML orchestré avec Prefect."""

import argparse
import subprocess
import sys

from prefect import flow, task

import main

FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def executer(commande):
    resultat = subprocess.run(commande, capture_output=True, text=True, check=False)
    print(resultat.stdout)
    print(resultat.stderr)
    return resultat.returncode


# ---------------------------------------------------------------- TASKS
@task(name="installer_dependances")
def installer_dependances():
    executer([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="formatage_code")
def formatage_code():
    executer([sys.executable, "-m", "black"] + FICHIERS)


@task(name="qualite_code")
def qualite_code():
    executer([sys.executable, "-m", "flake8", "--max-line-length=88"] + FICHIERS)


@task(name="securite_code")
def securite_code():
    executer([sys.executable, "-m", "bandit"] + FICHIERS)


@task(name="tests_unitaires")
def tests_unitaires():
    executer([sys.executable, "-m", "pytest", "test_pipeline.py"])


@task(name="lancer_api")
def lancer_api():
    executer_api = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    subprocess.run(executer_api, check=False)


@task(name="lancer_mlflow")
def lancer_mlflow():
    commande = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
    ]
    subprocess.run(commande, check=False)


@task(name="preparer_donnees")
def preparer_donnees():
    return main.prepare()


@task(name="entrainer_modele")
def entrainer_modele(X_train, y_train):
    return main.train(X_train, y_train)


@task(name="sauvegarder_modele")
def sauvegarder_modele(model):
    main.save(model)


@task(name="charger_modele")
def charger_modele():
    return main.load()


@task(name="evaluer_modele")
def evaluer_modele(model, X_test, y_test):
    return main.evaluate(model, X_test, y_test)


# ---------------------------------------------------------------- FLOWS
@flow(name="code")
def code_flow():
    formatage_code()
    qualite_code()
    securite_code()
    tests_unitaires()


@flow(name="all")
def all_flow():
    installer_dependances()
    code_flow()
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = entrainer_modele(X_train, y_train)
    sauvegarder_modele(model)
    evaluer_modele(model, X_test, y_test)


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = entrainer_modele(X_train, y_train)
    sauvegarder_modele(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = preparer_donnees()
    model = charger_modele()
    evaluer_modele(model, X_test, y_test)


@flow(name="api")
def api_flow():
    lancer_api()


@flow(name="mlflow")
def mlflow_flow():
    lancer_mlflow()


# ---------------------------------------------------------------- SCRIPT
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code", "api", "mlflow"],
        default="all",
    )
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
    elif args.flow == "mlflow":
        mlflow_flow()
