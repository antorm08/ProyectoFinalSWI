from fastapi import APIRouter, HTTPException

from app.services.smartretail import sales
from app.smartretail.sales_contract import SalesCatalog, SalesInfo, SalesInput, SalesResult

router = APIRouter(prefix="/smartretail/v1/estimacion", tags=["SmartRetail · Estimación"])


@router.get("/catalogos", response_model=SalesCatalog)
def catalogs():
    return sales.catalog()


@router.get("/modelo", response_model=SalesInfo)
def model():
    return sales.info()


@router.post("/ventas-referencia", response_model=SalesResult)
def estimate(profile: SalesInput):
    try:
        return sales.estimate(profile)
    except sales.SalesError as error:
        raise HTTPException(503, {"codigo": error.code, "mensaje": str(error)}) from error
    except ValueError as error:
        raise HTTPException(422, {"codigo": "perfil_invalido", "mensaje": str(error)}) from error
