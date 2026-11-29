"""Carga e inferencia del único snapshot aprobado para la demo retrospectiva M1."""
import hashlib
import io
import json
import math
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from app.core.config import DATA_DIR

DIRECTORY = DATA_DIR / "peru_compras" / "m1_montos_v1" / "montos"
VERSION = "m1_montos_v1"
CUT = "2025-01-01"
FEATURES = ("familia", "ruc_entidad")
SOURCE_HASH = "658d83a544b5f7871f490faa6afda9036b9dcc6d592866bcfb430707a90332ec"
MODEL_FILE = "candidato_offline.joblib"
MODEL_HASH = "30a7d84285c5d8cb7a4f4869fafe617de5d0a500ec988d5432bed9ae8584307f"
CATALOG_FILE = "catalogo_demo_v1.json"
CATALOG_HASH = "4678a117dec7b61cc2c1c0675bc59abfb07e87356ae4bc61bfc3e587d022248d"
CHART_FILE = "diagnosticos_2025.png"
CHART_HASH = "7aaf4e6eb4d0389efdf052b6986fcede0c621af488dd983b030ed16032a06746"
SKLEARN_VERSION = "1.9.1"
MIN_GROUP = 30


class Unavailable(Exception):
    """Error de configuración o integridad que no debe producir una estimación."""


class UnsupportedCase(Exception):
    """Entrada válida sintácticamente, pero fuera del catálogo admitido."""


def verified_bytes(directory: Path, filename: str, digest: str) -> bytes:
    path = directory / filename
    try:
        if path.resolve() != directory.absolute() / filename:
            raise Unavailable("Archivo redirigido: se requiere la copia local del snapshot.")
        with path.open("rb") as stream:
            content = stream.read(8 * 1024 * 1024 + 1)
    except FileNotFoundError as exc:
        raise Unavailable(f"Falta {filename} del simulador peruano. Consulta la guía de instalación de M1.") from exc
    except (OSError, RuntimeError) as exc:
        raise Unavailable("No se pudo leer el snapshot local del simulador peruano.") from exc
    if len(content) > 8 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != digest:
        raise Unavailable(f"La huella de {filename} no coincide con la versión evaluada.")
    return content


class Snapshot:
    def __init__(self, directory: Path):
        model_bytes = verified_bytes(directory, MODEL_FILE, MODEL_HASH)
        catalog = json.loads(verified_bytes(directory, CATALOG_FILE, CATALOG_HASH))
        if sklearn.__version__ != SKLEARN_VERSION:
            raise Unavailable(f"El simulador peruano requiere scikit-learn {SKLEARN_VERSION}.")
        # Joblib puede ejecutar código. Solo se deserializan los mismos bytes ya
        # verificados contra una huella fija en código, nunca contra un hash subido.
        try:
            artifact = joblib.load(io.BytesIO(model_bytes))
            pipeline = artifact["pipeline"]
            selection = artifact["seleccion"]
            reg = pipeline.regressor_
            if (artifact["schema"] != 1 or artifact["estado"] != "candidato_offline"
                    or selection["candidato"] != "familia_entidad_log"
                    or tuple(selection["variables"]) != FEATURES or selection["log1p"] is not True
                    or selection["fuente_sha256"] != SOURCE_HASH
                    or not isinstance(pipeline, TransformedTargetRegressor) or not isinstance(reg, Pipeline)
                    or not isinstance(reg.steps[0][1], OrdinalEncoder)
                    or not isinstance(reg.steps[-1][1], HistGradientBoostingRegressor)
                    or tuple(pipeline.feature_names_in_) != FEATURES or catalog["schema"] != 1
                    or catalog["corte"] != CUT or catalog["fuente_sha256"] != SOURCE_HASH
                    or catalog["minimo_par"] != MIN_GROUP
                    or catalog["familias"] != artifact["familias_conocidas"]):
                raise ValueError("Snapshot incompatible")
            check_is_fitted(reg.steps[-1][1])
        except (NotFittedError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise Unavailable("El pipeline peruano no es compatible con la versión evaluada.") from exc
        except Exception as exc:
            raise Unavailable("No se pudo cargar el pipeline peruano en este entorno.") from exc
        self.pipeline = pipeline
        self.families = frozenset(catalog["familias"])
        self.entities = catalog["entidades"]
        self.support = {(family, ruc): count for family, ruc, count in catalog["pares"]}
        admitted = {}
        for (family, ruc), count in self.support.items():
            admitted.setdefault(family, []).append(dict(ruc_entidad=ruc, nombre=self.entities[ruc], antecedentes=count))
        self.catalog = [
            dict(familia=family, entidades=sorted(entities, key=lambda e: (e["nombre"].casefold(), e["ruc_entidad"])))
            for family, entities in sorted(admitted.items())
        ]

    def estimate(self, family: str, ruc: str) -> tuple[float, int]:
        if family not in self.families:
            raise UnsupportedCase("Familia desconocida en el ajuste congelado.")
        if ruc not in self.entities:
            raise UnsupportedCase("Entidad desconocida en el ajuste congelado.")
        count = self.support.get((family, ruc))
        if count is None:
            raise UnsupportedCase(f"El par familia–entidad no tiene {MIN_GROUP} órdenes en el ajuste congelado.")
        case = pd.DataFrame([(family, ruc)], columns=list(FEATURES))
        with threadpool_limits(limits=2, user_api="openmp"):
            amount = float(self.pipeline.predict(case)[0])
        if not math.isfinite(amount):
            raise ValueError("Resultado no finito")
        return max(amount, 0.0), count


_snapshot = None
_lock = Lock()


def get_snapshot() -> Snapshot:
    global _snapshot
    with _lock:
        if _snapshot is None:
            _snapshot = Snapshot(DIRECTORY)
        return _snapshot
