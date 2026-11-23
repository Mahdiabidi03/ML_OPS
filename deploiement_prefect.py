"""deploiement_prefect.py : lancement planifié (1 fois par jour) des flows."""

from prefect import serve

from pipeline_prefect import all_flow, train_flow

if __name__ == "__main__":
    deploiement_all = all_flow.to_deployment(
        name="ml-pipeline-all", cron="0 8 * * *"
    )
    deploiement_train = train_flow.to_deployment(
        name="ml-pipeline-train", cron="0 9 * * *"
    )
    serve(deploiement_all, deploiement_train)
