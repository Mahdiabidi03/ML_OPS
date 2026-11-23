"""app.py : API REST FastAPI exposant la fonction predict()."""

from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"

app = FastAPI(title="API de prédiction de réadmission")

try:
    model = load_model(MODEL_PATH)
except Exception as erreur:  # modèle absent ou illisible
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {erreur}")
    model = None


class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        examples=[
            {
                "age": 7,
                "time_in_hospital": 5,
                "num_lab_procedures": 45,
                "num_procedures": 1,
                "num_medications": 15,
                "number_outpatient": 0,
                "number_emergency": 1,
                "number_inpatient": 2,
                "number_diagnoses": 8,
                "gender": 1,
                "change": 1,
                "diabetesMed": 1,
                "insulin": 1,
            }
        ],
    )


@app.get("/")
def accueil():
    return {"message": "API de prédiction opérationnelle. Voir /docs"}


@app.post("/predict")
def predict_route(requete: PredictRequest):
    if model is None:
        raise HTTPException(
            status_code=503, detail=f"Modèle non chargé. Vérifiez {MODEL_PATH}."
        )
    try:
        classe, proba = predict(model, requete.features)
    except ValueError as erreur:
        raise HTTPException(status_code=400, detail=str(erreur))
    except Exception as erreur:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {erreur}")
    return {
        "prediction": classe,
        "label": "Réadmis" if classe == 1 else "Non réadmis",
        "probabilite_readmission": round(proba, 4),
    }
