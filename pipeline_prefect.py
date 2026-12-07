"""pipeline_prefect.py : pipeline ML orchestré avec Prefect."""

import argparse
import subprocess
import sys
import os
from importlib.metadata import version
from prefect import flow, task

import main

FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DOCKER_USER = "VOTRE_USER_DOCKERHUB"
IMAGE_API = "mahdi_abidi_4das_i7_mlops"
IMAGE_MLFLOW = IMAGE_API + "_mlflow"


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


@task(name="docker_build")
def docker_build():
    executer(["docker", "build", "-t", IMAGE_API, "."])
    executer(
        [
            "docker",
            "build",
            "-f",
            "Dockerfile.mlflow",
            "--build-arg",
            f"MLFLOW_VERSION={version('mlflow')}",
            "-t",
            IMAGE_MLFLOW,
            ".",
        ]
    )


@task(name="docker_push")
def docker_push():
    for image in (IMAGE_API, IMAGE_MLFLOW):
        distant = f"{DOCKER_USER}/{image}:latest"
        executer(["docker", "tag", image, distant])
        executer(["docker", "push", distant])


@task(name="docker_run")
def docker_run():
    open("mlflow.db", "a").close()
    os.makedirs("mlartifacts", exist_ok=True)
    for nom in ("api_ml", "mlflow_ml"):
        executer(["docker", "rm", "-f", nom])
    executer(["docker", "run", "-d", "--name", "api_ml", "-p", "8000:8000", IMAGE_API])
    executer(
        [
            "docker",
            "run",
            "-d",
            "--name",
            "mlflow_ml",
            "-p",
            "5000:5000",
            "-v",
            f"{os.getcwd()}/mlflow.db:/mlflow/mlflow.db",
            "-v",
            f"{os.getcwd()}/mlartifacts:/mlflow/mlartifacts",
            IMAGE_MLFLOW,
        ]
    )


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
    cd_flow()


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


@flow(name="cd")
def cd_flow():
    docker_build()
    docker_push()
    docker_run()


# ---------------------------------------------------------------- SCRIPT
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "api",
            "mlflow",
            "cd",
        ],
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
    elif args.flow == "cd":
        cd_flow()
