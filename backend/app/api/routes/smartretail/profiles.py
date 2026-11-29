from fastapi import APIRouter, HTTPException

from app.services.smartretail import profiles
from app.smartretail.profiles_contract import Catalog, Cohort, ModelDetail

router = APIRouter(prefix="/smartretail/v1/perfiles", tags=["SmartRetail · Perfiles"])


@router.get("/cohortes", response_model=Catalog)
def catalog():
    return profiles.catalog()


@router.get("/modelo", response_model=ModelDetail)
def model():
    return profiles.catalog(model=True)


@router.get("", response_model=Cohort)
def cohorts(cohorte: int = 2024):
    if cohorte not in (2024, 2025):
        raise HTTPException(404, {"codigo": "cohorte_desconocida", "mensaje": "La cohorte solicitada no se contempla en M4."})
    try:
        snapshot = profiles.load()
    except profiles.ArtifactError as error:
        raise HTTPException(503, {"codigo": error.code, "mensaje": str(error)}) from error
    if snapshot.estado != "disponible":
        raise HTTPException(503, {"codigo": snapshot.estado, "mensaje": "La evaluación no respalda publicar perfiles."})
    return snapshot.cohortes[cohorte]
