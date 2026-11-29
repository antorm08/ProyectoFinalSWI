# Módulo 1 Perú · Simulador académico retrospectivo

## Qué demuestra y qué no

En el abastecimiento público peruano, el importe de las órdenes de Catálogos Electrónicos de Acuerdos Marco (CEAM) varía ampliamente incluso entre compras de la misma familia y entidad. Este módulo demuestra cómo formular una **regresión supervisada del monto total de una orden en soles**, servir un modelo congelado y compararlo con una referencia simple. La demostración no sirve para presupuestar una compra individual: no incorpora cantidades, composición, cotizaciones ni condiciones, y no se verificó el requerimiento previo de cada orden. Tampoco estima un precio unitario ni el volumen de órdenes: **M2 SARIMAX** pronostica cantidades agregadas por período.

**Fuente:** [PERÚ COMPRAS 2022–2025](https://www.datosabiertos.gob.pe/api/3/action/package_show?id=30932ab9-2ee8-44d6-98c3-64628397ebc9), 448 009 órdenes del consolidado `commerceai_peru_consolidacion/salidas/ordenes_peru_compras_2022_2025_COMPLETO.csv`. Se usa `TOTAL` como **etiqueta** en PEN; nunca como entrada. Las únicas entradas al modelo son `familia` (descripción normalizada del acuerdo) y `ruc_entidad` (11 dígitos como texto). Se excluyen subtotal, IGV, proveedor adjudicado, fechas, estados posteriores y documentos de la orden final. La versión peruana no usa datos ni modelos Olist; la vista `/retrasos` y sus API permanecen separadas.

## Entrenamiento y evaluación que se reutilizan

[`ml/peru/data.py`](../ml/peru/data.py) verificó procedencia, fechas e importes. [`ml/peru/montos.py`](../ml/peru/montos.py) comparó variantes con cortes temporales trimestrales de 2024 y seleccionó `OrdinalEncoder` + `HistGradientBoostingRegressor` sobre `log1p(TOTAL)` (pérdida absoluta; retorno a PEN con `expm1`). El ajuste final se congeló el **1 de enero de 2025** con **347 602** órdenes: último lote admitido, noviembre de 2024. Se aplicó un rezago simulado de 30 días al máximo de `FECHA_PROCESO` de cada lote; **no** es una fecha real de publicación. Las medianas de referencia se calcularon con la historia anterior de cada corte. Las **91 110** órdenes de 2025 no se usaron para ajustar el candidato ni elegir el baseline.

| Evaluación retrospectiva 2025 | Resultado |
|---|---:|
| MAE · Gradient Boosting | S/ 17 757,08 |
| MAE · Mediana histórica familia–entidad | S/ 17 718,41 |
| RMSE · Gradient Boosting | S/ 216 580,66 |
| R² · Gradient Boosting | −0,00100 |

**Gradient Boosting no superó al baseline**. Para el grupo por encima del P99 del ajuste, el MAE de HGB fue S/ 793 660,08 y los errores fueron hacia abajo. El MAE es un promedio histórico de errores absolutos, no un máximo, margen o intervalo para un pedido. Las métricas describen la **prueba original completa**, no una evaluación aparte de los pares admitidos por la demo ni del rendimiento actual.

La [evaluación offline](evaluacion_peru_montos.md) se conserva como registro; su decisión de **no habilitar uso operativo** no cambió. La [alternativa agregada](alternativas_prediccion_peru.md), la [viabilidad individual](viabilidad_prediccion_individual_peru.md) y la [auditoría de precios por línea](cobertura_precios_unitarios_peru.md) son antecedentes, no fuentes del modelo servido.

## Arquitectura

La vista React `/peru/montos` usa `GET /api/peru/v1/montos/catalogos` para ofrecer entidades por familia. El catálogo tiene **2 768 pares de 21 familias y 992 entidades**, calculados sin montos desde las filas del ajuste congelado; el nombre identifica al comprador y no entra al modelo. Solo se admiten pares con 30 o más antecedentes (a partir del umbral del baseline original, **no** una garantía de calidad). El encoder original puede agrupar categorías poco frecuentes incluso dentro del catálogo.

`POST /api/peru/v1/montos/estimar` solo admite:

```json
{"familia":"ÚTILES DE ESCRITORIO, PAPELES Y CARTONES","ruc_entidad":"20221150733"}
```

Devuelve el importe en PEN, modo retrospectivo, versión, corte, huella y número de antecedentes del par. `422` indica datos inválidos, categoría desconocida o par sin soporte; `503`, ausencia del snapshot, incompatibilidad o fallo de inferencia. No hay reserva con la mediana, Olist ni números de ejemplo cuando falla el modelo. `GET /api/peru/v1/montos/diagnostico` sirve el PNG original verificado.

El backend controla la ruta local, el SHA-256 fijado en código, la versión exacta de scikit-learn, el esquema, el origen y la lista blanca. Solo deserializa los mismos bytes del candidato ya verificado. El proceso carga una vez por arranque bajo demanda y no entrena ni lee CSV para atender solicitudes. El catálogo se verifica por separado. No se aceptan binarios, rutas ni hashes enviados por el cliente. No usar un artefacto de origen desconocido: `joblib` no es un formato seguro para contenido no confiable.

## Ejecutar localmente (PowerShell)

Desde la raíz del repositorio, con Python 3.12 y Node instalados. Si el entorno existente funciona, reutilízalo. Para preparar sus dependencias si faltan:

```powershell
python -m venv backend/.venv
$py = '.\backend\.venv\Scripts\python.exe'
& $py -m pip install -r backend/requirements.txt 'scikit-learn==1.9.1' 'pandas==3.1.1' 'numpy==2.5.5' 'joblib==1.6.0'
```

Verificar que en `data/peru_compras/m1_montos_v1/montos/` existan el `candidato_offline.joblib` original, la evaluación `metricas.json` y `diagnosticos_2025.png` para el gráfico. El candidato aprobado tiene SHA-256 `30a7d84285c5d8cb7a4f4869fafe617de5d0a500ec988d5432bed9ae8584307f`. Los archivos de datos y modelos están ignorados por Git; no vienen con un checkout. **Recupera el snapshot evaluado de la copia local de confianza.** Para generar solo el catálogo a partir del snapshot y el dataset local:

```powershell
& $py -m ml.peru.catalogo_montos
```

No reentrena y no sobrescribe un catálogo distinto. Si se perdió el derivado o el binario, la [receta de reproducción offline](evaluacion_peru_montos.md#7-reproducción-y-artefactos) describe cómo regenerar la misma corrida en un directorio **nuevo**, con los mismos datos/entorno y sin reemplazar resultados. Para usar una copia reproducida, solo recuperar los archivos exactos verificados y completar el snapshot local; si las huellas no coinciden, detenerse. La aplicación no reentrena ni cambia de modelo para recuperar archivos faltantes.

Arrancar el backend **desde la raíz**:

```powershell
& $py -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

En otra terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Abrir `http://localhost:5173/peru/montos` o **Montos de compra · Perú** en el menú. API interactiva: `http://localhost:8000/docs`.

### Demostración al profesor

1. Seleccionar **ÚTILES DE ESCRITORIO, PAPELES Y CARTONES** y **Municipalidad Distrital de Yarabamba** (`20221150733`). Pulsar **Estimar monto**: el modelo congelado devuelve **S/ 813,36** redondeados para mostrar y **247 antecedentes**. No es el costo de una orden real concreta.
2. Mostrar la advertencia y la sección de 2025. Comparar los dos MAE y abrir **Metodología y diagnóstico**. El PNG original muestra real frente a estimado, distribución de errores y MAE mensual; no es un gráfico de confianza.
3. En Swagger, intentar el RUC `00000000000` o añadir `TOTAL` al JSON: el endpoint responde `422`, no inventa un importe. Explicar que tampoco responde con una cifra si falta el modelo (`503`).
4. Abrir **Tiempo de entrega** (`/retrasos`) y explicar que es Olist, no un respaldo del simulador peruano. Distinguir el monto individual de los conteos agregados de SARIMAX.

### Verificación

```powershell
& $py -m pip install httpx
$env:COMMERCEAI_MONTOS_RUN = 'm1_montos_v1'
& $py -m unittest ml.tests.test_peru_montos_api ml.tests.test_peru_montos ml.tests.test_delivery_duration_api ml.tests.test_delivery_regression ml.tests.test_delay_evaluation ml.tests.test_delay_improvement
cd frontend
npm run build
npm run test:e2e -- --grep 'M1 Perú|ETA ejecuta'
```

Playwright usa el backend real para inferencia y la regresión Olist; simula solo el error de catálogo en una prueba de UI. Genera capturas de la demo en `frontend/test-results/`, ignoradas por Git. El gráfico local y el manifiesto de evaluación son evidencia adicional para la exposición.
