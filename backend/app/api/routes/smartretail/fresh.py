from fastapi import APIRouter, File, HTTPException, Response, UploadFile

from app.services.smartretail import fresh
from app.services.smartretail.fresh_input import MAX_BYTES, ImageError
from app.smartretail.fresh_contract import Catalog, FreshResult, ModelInfo

router = APIRouter(prefix="/smartretail/v1/catalogo", tags=["SmartRetail · Productos frescos"])


@router.get("/categorias", response_model=Catalog)
def categories():
    return fresh.catalog()


@router.get("/modelo", response_model=ModelInfo)
def model():
    return fresh.catalog(details=True)


@router.post("/clasificar", response_model=FreshResult, responses={400: {}, 413: {}, 503: {}})
def classify(response: Response, imagen: UploadFile = File(...)):
    try:
        result = fresh.classify(imagen.file.read(MAX_BYTES + 1))
    except ImageError as error:
        raise HTTPException(error.status, str(error)) from error
    except fresh.FreshError as error:
        raise HTTPException(503, {"codigo": error.code, "mensaje": str(error)}) from error
    response.headers["X-Model-SHA256"] = result.meta.modelo_sha256
    return result
