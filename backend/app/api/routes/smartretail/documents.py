from fastapi import APIRouter, HTTPException

from app.services.smartretail import documents
from app.smartretail.document_contract import DocumentCatalog, DocumentInfo, Slug, SummaryRequest, SummaryResult, TechniqueInfo

router = APIRouter(prefix="/smartretail/v1/documentos", tags=["SmartRetail · Documentos"])


@router.get("", response_model=DocumentCatalog)
def catalog():
    return documents.catalog()


@router.get("/tecnica", response_model=TechniqueInfo)
def technique():
    return documents.technique()


@router.get("/{documento_id}", response_model=DocumentInfo)
def details(documento_id: Slug):
    try:
        return documents.get_document(documento_id).meta
    except documents.DocumentError as error:
        raise HTTPException(error.status, {"codigo": error.code, "mensaje": str(error)}) from error


@router.post("/resumir", response_model=SummaryResult)
def summarize(data: SummaryRequest):
    try:
        return documents.summarize(data.texto, data.documento_id, data.seccion_id, data.n_oraciones, data.tecnica)
    except documents.DocumentError as error:
        raise HTTPException(error.status, {"codigo": error.code, "mensaje": str(error)}) from error
