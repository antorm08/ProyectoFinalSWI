# Plan técnico de rework — SmartRetail Perú

**Fases 0–5 · Preparación y cinco módulos académicos** · 29 de noviembre de 2026

**Rama:** `rework/smartretail-peru` · **Referencia funcional:** `main` en `8494c5479f65c47ba83317c8f630bd74a6e7d624`

## 1. Alcance y protección de la referencia

SmartRetail Perú apoyará a trabajadores independientes, pequeños comerciantes minoristas y sus asesores: contrastar ventas declaradas con negocios comparables, observar el contexto sectorial, categorizar frescos, explorar perfiles de gestión y resumir información oficial. No pronosticará las ventas de una tienda, no calificará negocios ni emitirá recomendaciones crediticias.

El `git status` inicial mostró solo `?? docs/contexto_tecnico_reformulacion.md`, sin cambios preparados ni cambios rastreados. La rama nueva parte del mismo `HEAD` y conserva intacto ese archivo preexistente. No hay commits nuevos. Se trabaja exclusivamente en `D:\ProyectoFinalSWI` (raíz); `commerceai/` es una copia histórica y no se usa. Se mantienen CommerceAI, sus rutas `/api/delay/*`, `/api/demand/*`, `/api/products/*`, `/api/sellers/*`, `/api/reviews/*`, `/api/health` y `/api/peru/v1/montos/*`, y los experimentos de Perú Compras. No se cambia la ruta `/` ni la navegación en Fase 0.

| Fase | Módulo o entrega | Estado de SmartRetail |
|---|---|---|
| 0 | Referencia Git, fuentes, contratos y evaluación | Preparación y verificación de fuentes; sin cambios de ejecución. |
| 1 | M2 · Pronóstico del mercado | Implementado, evaluado retrospectivamente, integrado y verificado para demo local. [Pruebas y evidencia de M2](smartretail/mercado.md). Sin validación prospectiva. |
| 2 | M5 · Documentos comerciales | Integrado: texto libre y dos boletines verificados. [Documentación y evaluación](smartretail/documentos.md). Validación humana pendiente. |
| 3 | M1 · Estimación comercial | Integrado como referencia transversal con abstención. [Protocolo y resultados](smartretail/estimacion.md); comparación 2025 retrospectiva. |
| 4 | M4 · Perfilamiento | Integrado para exploración agregada: dos perfiles ENAHO bajo una representación explícita. [Protocolo, resultados y sensibilidad](smartretail/perfiles.md). |
| 5 | M3 · Frescos por foto | Integrado y evaluado en Grocery Store Dataset; [resultados y entorno CPU](smartretail/catalogacion.md). Generalización peruana no validada. |
| 6 | Dashboard, navegación y presentación | Integrado: inicio con estado de los cinco módulos y navegación común. [Integración](smartretail/integracion.md). |
| 7 | Instalación limpia y validación final | Pendiente. |

En adelante, distinguir **propuesto** (contrato aprobado), **implementado** (código ejecutable), **evaluado offline** (resultados trazables, sin inferencia web), **integrado** (API y UI consumen salida real), y **verificado** (pruebas, instalación y alcance aprobados). Un resultado del estudio previo no es una evaluación final. Un módulo puede estar verificado para demo y seguir condicionado para uso operativo.

## 2. Estructura modular propuesta

```text
fuentes externas verificadas → ml/smartretail/ (ETL + evaluación offline)
                             → snapshot local con manifiesto + métricas
React /smartretail/* → FastAPI /api/smartretail/v1/* → servicios → snapshot
```

- **Rutas nuevas:** `backend/app/api/routes/smartretail/` para endpoints, `backend/app/smartretail/` para esquemas y registro de snapshots y `backend/app/services/smartretail/` para servicios. En su fase se registran en `backend/app/main.py`; Fase 0 no crea rutas activas.
- **Pipelines:** `ml/smartretail/` con preparación por fuente, evaluadores y exportadores. El verificador de Fase 0 está aislado; no se importa desde FastAPI. Uso de datos locales solo en procesos offline, no descargar ni entrenar durante una solicitud.
- **React:** `frontend/src/pages/smartretail/` y `frontend/src/api/smartretail.ts`, reutilizando el transporte de `api/client.ts`, `useApi`, `components/common.tsx` y, si resulta adecuado, un layout compartido con identificación de dominio. Abrir `/smartretail/mercado`, `/smartretail/documentos`, `/smartretail/estimacion`, `/smartretail/perfiles` y `/smartretail/catalogacion` sucesivamente. No cambiar los datos detrás de las rutas históricas.
- **Datos:** originales en directorio externo; derivados/snapshots también pueden quedar fuera, o en `data/smartretail/` ignorado por Git. En fases futuras, `SMARTRETAIL_SNAPSHOT_DIR` optativo apuntará a un directorio de artefactos aprobados de solo lectura. Compose montará solo lo necesario para servir. Versionar configuraciones, detectores, métricas agregadas y manifiestos aprobados; no fuentes sin autorización, credenciales, claves de encuesta, fotos ni pesos.
- **Manifiesto de artefacto futuro:** versión de esquema, ID de fuente y huella completa, fecha de acceso/corte, cobertura, transformaciones y exclusiones, protocolo/splits, versiones de software, dependencias, versión de modelo, huella y formato, métricas por cohorte, límites y uso permitido. No cargar `joblib` de origen no confiable. Para servicio, comprobar identidad e integridad de los bytes antes de deserializar.

### Archivos reales reutilizables y cambios previstos por fase

| Fase | Crear | Reutilizar o adaptar en su fase, sin reemplazar comportamiento histórico |
|---|---|---|
| 0 | `docs/smartretail_rework_plan.md`, `docs/smartretail/sources.json`, `ml/smartretail/verify_sources.py`, `ml/tests/test_smartretail_sources.py` | `.gitignore`: excluir `/data/smartretail/`. |
| 1 · M2 | `ml/smartretail/{market_data,market_evaluation}.py`, `backend/app/api/routes/smartretail/market.py`, `backend/app/services/smartretail/market.py`, `frontend/src/pages/smartretail/Market.tsx` | Patrones de `ml/demand_series.py`, `ml/evaluate_demand.py`, `backend/app/services/demand_model.py`, `frontend/src/pages/Demand.tsx` y `frontend/src/components/DemandChart.tsx`. No reutilizar calendario brasileño, métricas semanales ni fallback sintético. |
| 2 · M5 | Curación/extracción offline, catálogo y vista `Documents.tsx`, servicio y rutas documentales | `backend/app/services/summary_service.py` (`vectorize`, `textrank_scores`, `mmr_select`), `frontend/src/pages/Reviews.tsx`, `ml/evaluate_reviews.py`, `ml/tests/test_reviews.py`. No usar léxicos ni estrellas. |
| 3 · M1 | ETL ENAHO compartido, evaluador/exportador, servicio, contrato y `SalesReference.tsx` | Patrones de `ml/compare_delivery_regression.py`, `backend/app/services/delivery_duration_service.py` y `frontend/src/pages/Delay.tsx`. No usar el contrato ni los binarios ETA o CEAM. |
| 4 · M4 | Evaluador de perfiles, exportación agregada, servicio, contrato y `BusinessProfiles.tsx` | Patrones de `ml/train_sellers.py`, `ml/evaluate_sellers.py`, `backend/app/services/seller_service.py` y `frontend/src/pages/Sellers.tsx`. No usar variables de logística Olist. |
| 5 · M3 | Preparador Grocery, experimento/exportador, servicio, contrato y `FreshProducts.tsx` | `ml/train_products.py`, `ml/evaluate_products.py`, `backend/app/services/product_service.py`, `backend/app/api/routes/products.py`, `frontend/src/pages/Products.tsx`: reaprovechar carga, límites y top-k, no clases, preprocesamiento ni umbral. |
| 6–7 | Dashboard y estado propios, pruebas de extremo a extremo y manuales SmartRetail | `frontend/src/App.tsx`, `Layout.tsx`, `SystemContext.tsx`, `api/client.ts`, `docker-compose.yml`, `backend/Dockerfile` y suites actuales como regresión. Promover el perfil principal solo tras aprobación y demo limpia. |

## 3. Fuentes y verificación reproducible

El [manifiesto inicial](smartretail/sources.json) fija URL, fecha, formato, bytes, SHA-256, cobertura, condiciones, variables, preparación y uso de cada fuente. La referencia local procede del estudio de viabilidad: **12 archivos**, sin moverlos del directorio temporal. Las huellas verifican identidad con el ejemplar inspeccionado, no son firmas del editor ni una licencia.

| Grupo | Archivo(s) fijados | Disponibilidad y alcance |
|---|---|---|
| ENAHO | `enaho24.zip`, `enaho25.zip`, `enaho24-500.zip`, `enaho25-500.zip` y los dos diccionarios PDF | Residentes en el temporal. En los `.dta` principales del módulo 77: 19.637 y 18.737 filas; en los módulos 500: 85.992 y 84.853. Son personas/actividades observadas, no ventas sucesivas por tienda. |
| Mercado | `ventas-ago.xls`, `bcrp.json` | Principal: 152 meses ene. 2014–ago. 2026, seis clases y total; respaldo `PN01767AM`, 393 meses ene. 1994–sep. 2026. El JSON también incluye dos indicadores de pagos, no habilitados como objetivos en Fase 1. |
| Imágenes | `grocery.zip`, `mobilenet_v2-7ebf99e0.pth` | El ZIP local corresponde a `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc`; 5.421 fotos naturales en la revisión inspeccionada. Los pesos son **inicialización externa**, no el clasificador de SmartRetail. Sin fotos peruanas autorizadas para prueba. |
| Texto | `inei2026.pdf`, `produce.pdf` | PDFs fuente descargados, no corpus listo. INEI n.º 9, setiembre 2026, datos de julio; PRODUCE enero 2026. Falta verificar bloques, licencia de redistribución y referencias humanas. |

Desde la raíz, con Python 3.11+ y sin dependencias externas:

```powershell
$fuentes = Join-Path $env:LOCALAPPDATA 'Temp\opencode\smartretail-evidence-20261129'
python -B -m ml.smartretail.verify_sources --root $fuentes
# Solo las dos fuentes de la fase siguiente:
python -B -m ml.smartretail.verify_sources --root $fuentes --module M2
```

**Adquisición reproducible:** `sources.json` da la URL exacta y el nombre local. Ejemplo para descargar las dos fuentes de M2 en una carpeta nueva:

```powershell
$carpetaNueva = Join-Path $env:LOCALAPPDATA ("Temp\opencode\smartretail-M2-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $carpetaNueva | Out-Null
$catalogo = Get-Content docs/smartretail/sources.json -Raw | ConvertFrom-Json
foreach ($fila in ($catalogo.sources | Where-Object { $_.modules -contains 'M2' })) {
    curl.exe -fL $fila.url -o (Join-Path $carpetaNueva $fila.file)
    if ($LASTEXITCODE -ne 0) { throw "No se descargó $($fila.id)" }
}
python -B -m ml.smartretail.verify_sources --root $carpetaNueva --module M2
```

No aceptar un HTML con 200 ni reemplazar el snapshot anterior. PRODUCE y BCRP revisan cifras; si una nueva descarga difiere, conservar ambas versiones, inspeccionar el cambio y registrar deliberadamente un nuevo manifiesto. La descarga Grocery originalmente salió de `master`; el commit fijado en el manifiesto es la evidencia del ejemplar recibido. Un ZIP regenerado desde ese commit puede tener otro SHA del contenedor; comprobar primero revisión y contenido y registrarlo como otro snapshot, sin relajar la verificación. Las fuentes de encuesta accesibles al público no se redistribuirán por defecto. El verificador es offline y de solo lectura; los parsers semánticos corresponden a cada fase.

## 4. Contratos iniciales de los cinco módulos

Contratos de diseño, **no endpoints registrados**. Prefijo `/api/smartretail/v1`. `meta` de toda respuesta exitosa: `schema_version: 1`, `modo`, `fuentes[]` (`id`, `institucion`, `url`, `cobertura` con `desde`/`hasta` ISO o nulos y `nota`), `snapshot_id` cuando corresponda, `modelo_id` si aplica y `advertencias: string[]`. Los futuros validadores deben rechazar campos desconocidos en cuerpos JSON, valores no finitos y períodos imposibles. No proyectar una fecha de acceso como si fuera la de observación.

**Errores comunes:** `422` entrada inviable o inválida; `404` recurso explícito desconocido; `503` fuente/artefacto conocido pero faltante, inválido o no cargable; `413` tamaño excesivo; `415` formato no admitido cuando aplique. Error normalizado propuesto: `{"detail":{"codigo":"snapshot_no_disponible","mensaje":"…"}}`, con validación FastAPI tipada para campos. El cliente nuevo deberá manejar ambas formas sin alterar el contrato histórico. Una abstención es un **resultado explícito**, no una cifra de reemplazo ni un falso éxito de inferencia. No hay fallback silencioso entre dominios ni entre series.

| Módulo y ruta propuesta | Entrada | Salida y límites |
|---|---|---|
| **M2** `GET /mercado/pronostico` | `indicador=produce_ciiu_4711` o `bcrp_pn01767am`; `horizonte_meses: int` 1–3; `historico_meses: int` 12–120 (por defecto 36). | `indicador`, `unidad` (`PEN_MILLONES` o `INDICE_2007_100`), `frecuencia: mensual`, `ultimo_mes_observado`, `metodo`, `referencia`, `serie[]` con `mes: YYYY-MM`, `tipo: historico\|pronostico`, `valor`, `inferior/superior: float\|null`; evaluación por horizonte con `mae`, `rmse`, `mase`, `sesgo`, `n` y fecha/corte. Mostrar escenario sectorial, nunca ventas de una tienda. Fuente BCRP solo a petición explícita. |
| **M5** `GET /documentos`, `POST /documentos/resumir` | Exclusivamente `documento_id` del catálogo o `texto: string` de 20–200.000 caracteres; `n_oraciones: int` 1–15. No URL remota, PDF ni OCR. | `resumen`, `oraciones_originales`, `oraciones_resumen`, `citas[]` con `texto`, `pagina: int\|null`, `seccion: string\|null`, `orden`; para documentos, objeto con título, institución, fecha de publicación, período de referencia y URL. Sin estrellas ni léxicos de reseñas. Texto sin oración elegible devuelve `422`; faltan anclas o la sección aprobada, `503`. |
| **M1** `POST /estimacion/ventas-referencia` | `ciiu4`, `departamento` en catálogos; `registro`, `contabilidad`, `lugar` como enums normalizados; `antiguedad_meses`, `personas_ocupadas`, `meses_operados_12m` (0–12). `tenencia_local` y `internet_local` admiten `no_aplica` explícito distinto de `desconocido`, solo si su aporte se verifica. Nunca ventas, compras, utilidad, claves ni ponderadores. | `estado: estimado\|sin_soporte`, `referencia_pen: float\|null`, `moneda: PEN`, `metodo`, `cohorte`, `evidencia_soporte` agregada y `meta.modo: referencia_transversal`. No se promete rango predictivo; podría añadirse después de calibración independiente. Entrada válida pero sin soporte → sin cifra. |
| **M4** `GET /perfiles` | `cohorte` disponible en snapshot (inicialmente estudio ENAHO 2024/2025). Sin ID, formulario de asignación ni detalle de encuesta. | `cohorte`, `n_incluidos`, `n_excluidos`, `k`, `metodo`, `perfiles[]` con etiqueta descriptiva, conteo y resúmenes agregados; `evaluacion` con separación/estabilidad de la configuración exportada. No publicar celdas menores de 20 sin una regla de supresión más exigente acordada. |
| **M3** `POST /catalogo/clasificar` | Multipart `imagen`; límite inicial de diseño **5 MiB y 20 megapíxeles**, formatos JPEG/PNG. Normalizar EXIF y pasar a RGB. | `estado: sugerencia\|revisar`, `categoria: string\|null`, `top_k[]` con `clase_id`, `etiqueta_es`, `puntuacion`, `taxonomia_version`, `revision_motivo` y `meta`. Sin criterio calibrado, el resultado exige revisión; ningún valor equivale a certeza. Si no hay modelo servido, `503`, no una clase por defecto. |

Los IDs gruesos del corpus visual serán `0` Manzana, `7` Melón, `9` Naranja, `13` Pera, `18` Mandarina tipo satsuma, `38` Pimiento, `39` Papa, `41` Tomate. Fase 5 revalida etiquetas y apoyos por split; `Pepper` no significa clasificación entre variedades locales.

## 5. Protocolos y puertas de aceptación

**Reglas comunes:** métricas del estudio de viabilidad son diagnóstico de desarrollo; si una ventana ya influyó en elecciones, no es una prueba virgen. Congelar filtros, semillas, manifiestos, candidatos y regla de aprobación **antes** de abrir un conjunto nuevo. Guardar predicciones o agregados evaluables sin claves de encuesta. Toda demo debe usar operaciones reales, fuente/cobertura/limitaciones visibles, estados de error, pruebas de integración API/UI y una instalación reproducible. No usar datos sintéticos para resolver la tarea. Los umbrales siguientes son criterios de diseño y han de fijarse con los datos de desarrollo y docentes, no ajustarse al test.

- **M2, Fase 1.** Limpieza: separar filas mensuales de totales anuales, alias de meses, valores no finitos, cobertura sin solapamientos, escala de miles de PEN a millones y conciliación de seis clases; distinguir defecto del XLS, revisión de edición y cambio de muestra. JSON BCRP: fijar código/posición, omitir `n.d.` solo donde no hay cobertura, no rellenar huecos internos. Cortes expansivos por origen, medir **1, 2 y 3 meses**, sin exógenas no publicadas en origen. Comparar último valor, ingenuo estacional de 12 meses y promedio reciente con Holt-Winters/ETS y un SARIMA parsimonioso ajustado solo en desarrollo. Reportar MAE, RMSE, MASE (denominador estacional del ajuste de cada origen), sesgo `estimado-real`, no convergencias y sensibilidad al quiebre de 2020, al inicio de ventana y al rezago de publicación. Congelar antes de abrir meses posteriores al snapshot de viabilidad; reunir suficientes orígenes con datos fechados y guardar revisiones. Mientras no haya prueba nueva, exponer solo evidencia de desarrollo/retrospectiva. Un candidato complejo que no mejore en MAE al mejor baseline a un mes, que se degrade materialmente a 2–3 meses o que no converja de forma consistente no se promueve; seleccionar baseline si supera los controles. **Sin bandas en la primera versión:** `null`; si se añaden, calibrar fuera del ajuste y medir cobertura y ancho por horizonte, nunca sumar bandas como intervalo total.
- **M5, Fase 2.** Separar corpus de entrada de conjunto con referencias. Antes de comparar, dos revisores identifican ideas clave, fuente, página, cifra, unidad y período y concilian desacuerdos. Separar documentos de ajuste de heurísticas y validación por documento/edición; no dividir páginas de la misma edición entre ambos. Comparar primeras k oraciones, TextRank clásico y TextRank+MMR con presupuesto equivalente. Medir cobertura de ideas, redundancia, coherencia humana, fidelidad de cifras y trazabilidad. Aceptar para demo solo secciones de extracción validada con todas las citas verificables y sin errores de cifra/período observados en los casos de aceptación. Verificar derechos antes de distribuir extractos. El flujo manual sigue disponible sin corpus.
- **M1, Fase 3.** Leer `activida` como texto (`'1'` en los archivos verificados). Unir módulos del mismo año por `conglome,vivienda,hogar,codperso`, con cardinalidad uno a uno en la actividad principal; exigir `e13b == 2`, `p507` en 1/2 y CIIU `p506r4` en división 47. Objetivo `e17t` válido, no inferir cero de un salto. Excluir filas de prueba de hogares repetidos en ajuste y revisar estructura panel/conglomerados; claves nunca se publican ni entran al modelo. Separar saltos de categorías desconocidas, detectar atípicos sin borrar colas del test, y fijar soporte mínimo por cohorte (propuesta inicial: 30 en ajuste para `lugar × división`, complementar con validación de nivel CIIU). Evaluar mediana global y por grupo con soporte, Ridge en log, cuantílica e HGB. Reportar MAE, RMSE, MedAE, sesgo, soporte/abstención y errores por lugar, CIIU y sobre P95 calculado solo en ajuste. Contrastar sensibilidad ponderada y remuestreo por conglomerado. No promocionar un modelo solo por MAE si empeora sesgo o colas inaceptablemente. El corte 2024→2025 ya se exploró; si se usa para selección, requerir ola no vista antes de afirmar desempeño independiente. Nunca ETA ni montos CEAM como respaldo.
- **M4, Fase 4.** Cohortes compatibles ENAHO; variables `e6a/e6b`, `e8a`, `e9a`, `e1`, `e1b`, `e2`. No usar `e3`/`e4a5` de entrada por los saltos que explicaron un agrupamiento artificial. No incluir ventas en la distancia inicial; se permiten como diagnóstico agregado externo. Comparar tipología simple y K-Means con jerárquico Ward sobre representación comparable y Gower/k-medoids si las mixtas lo justifican. Barrer `k` y pesos predeclarados; medir Silhouette, tamaños, ARI de remuestreo por conglomerado y sensibilidad a escala, exclusiones y cohorte. No fijar `k=4`. Aceptar perfiles legibles, con soporte, que no reproduzcan solo un faltante y cuya interpretación sobreviva a variaciones razonables; si no, mantener diagnóstico offline. No hay asignación individual ni uso crediticio/sancionador.
- **M3, Fase 5.** Mantener `train/val/test` del corpus, comprobar bytes, tipo, decodificación, hashes, casi duplicados y grupos por sesión/tienda si existen. Sellar un conjunto local autorizado de tiendas/sesiones no usadas para ajustar, con clases acordadas y entradas fuera de dominio; revisar etiquetas y no incorporar ejemplos que identifiquen personas. Mayoría y rasgos de color como baselines; MobileNetV2 cabeza ligera/afinación y EfficientNet-B0 solo si aporta. Reportar accuracy, F1 macro, precisión/recall y soporte por clase, matriz de confusión y latencia/RAM CPU; para abstención, curva cobertura–error y desempeño OOD con umbral definido en validación. Los resultados de Grocery ya vistos no validan generalización local. No usar el umbral de moda. En Fase 5 pinnear una **pareja CPU Torch/torchvision** validada por importación, exportación y pruebas tanto de Grocery como del TorchScript histórico; no mezclar intérpretes ni cambiar el entorno operativo en Fase 0.

## 6. Bloqueos y arranque concreto de M2

| Bloqueo | Contención |
|---|---|
| Las series publicadas tienen rezagos/revisiones; no se reconstruyeron vintages completos. | Archivar anexos por edición y contrastar solapamientos. Informar qué ventanas son revisadas y qué rezago se simuló. No presentar la proyección como validación en tiempo real. |
| El anexo anterior tenía celdas `23` que no reconciliaban con el total; el conjunto cambió en 2016. | Prueba de integridad del mayor nuevo y de rechazo a corrupción; no corregir automáticamente usando otro mes o BCRP. |
| ENAHO transversal, sesgo en ventas altas, sector 4711 con soporte mínimo; ponderación pendiente. | División minorista 47, cortes por hogar, sensibilidad ponderada, resultados por cola, abstención. |
| Cambio de dominio visual y dependencia incompatible para el entrenador actual. | Piloto independiente local y par CPU compatible antes de promover la nueva vista; preservar la inferencia funcional existente. |
| Licencia/redistribución de algunos datos y extractos no confirmada; resúmenes de referencia ausentes. | Descargar del origen y ejecutar offline; no publicar crudos. Validar derechos y preparar evaluación humana. |

**Secuencia aprobada para Fase 1 (referencia de ejecución):**

1. Ejecutar el verificador `--module M2` y registrar SHA. Comenzar con `ventas-ago.xls` y `bcrp.json` fijados, no con enlaces reconsultados por la API de la aplicación. Adquirir en un directorio nuevo el anexo siguiente cuando exista; conservarlo como vintage.
2. Crear `ml/smartretail/market_data.py`; formatear observaciones `serie_id, mes, valor, unidad, fuente_id, vintage`. Validar el snapshot principal de **152** meses y respaldo de **393**, conciliación de clases y que el objetivo principal sea `4711`, no `TOTAL`. Añadir tests para alias reales, `n.d.`, filas anuales, duplicados, unidad y anomalía del anexo anterior. Si se necesita `xlrd` para BIFF `.xls`, se instala **solo en el entorno offline de ML** y se fija su versión tras comprobarla, no se añade al runtime web.
3. Congelar protocolo de backtest, implementar baselines y candidatos, separar evaluación exploratoria de corte posterior, publicar métricas/cobertura y decisiones. No reusar evaluación diaria de Olist. Si faltan vintages nuevos o hay convergencias dudosas, declarar el alcance de demo y servir explícitamente un baseline verificado o una evaluación retrospectiva, no maquillar la decisión.
4. Exportar un snapshot controlado, conectar `GET /api/smartretail/v1/mercado/pronostico` y `/smartretail/mercado`; ambos mostrarán serie, fecha de corte, horizonte y limitaciones. Verificar `422/503`, comparación contra referencia, ausencia de fallback ficticio y regresión histórica. Revisar antes de pasar a M5.

## 7. Comprobaciones efectuadas en Fase 0

| Comprobación | Resultado |
|---|---|
| `python -B -m ml.smartretail.verify_sources` con el directorio temporal | **12/12** archivos verificados por tamaño, cabecera y SHA-256; también la revisión del ZIP de Grocery. El filtro `--module M2` dio **2/2**. No se volvieron a descargar ni se inspeccionaron desde la app. |
| `python -B -m unittest ml.tests.test_smartretail_sources -v` | **6/6**: cobertura del manifiesto, nombres no válidos, duplicado, faltante, tamaño/huella, HTML en lugar de PDF, revisión ZIP y códigos de salida. |
| Regresión Python de la base operativa | **177 aprobadas**, con `ml/tests/test_products.py` excluido explícitamente: la pareja Torch/torchvision del entorno de entrenamiento sigue pendiente. No se modificó ese entorno. |
| `npm.cmd --prefix frontend run build` | Aprobado; advertencia ya conocida por tamaño del bundle. |
| `npm.cmd --prefix frontend run test:e2e -- --project=desktop` con FastAPI local | **29/29**, incluidos inferencia histórica de imágenes y simulador de Perú Compras. No se repitieron otros tamaños. |
| `git diff --check` y `git check-ignore data/smartretail/source.dta` | Sin errores de whitespace; se confirmó exclusión de fuentes nuevas. `main` y `HEAD` de la rama nueva siguen en `8494c54`; la auditoría previa se conservó sin cambios. |

## 8. Cierre de Fase 1 y siguiente revisión

Se integró únicamente M2: `/smartretail/mercado` y `/api/smartretail/v1/mercado/{indicadores,historico,pronostico}`. Los dos indicadores responden con sus propias unidades y horizontes 1–3. Se instalaron snapshots locales verificables con Holt-Winters en PRODUCE y el ingenuo estacional en BCRP. La [documentación de M2](smartretail/mercado.md) conserva el protocolo fijado, métricas comparables, fallos, huellas, instrucciones y límites. La revisión temporal con nuevos datos sigue pendiente; esta falta de prueba no se oculta en UI o API.

**Punto de parada:** revisar M2 antes de abrir la Fase 2 (M5). No se inició el corpus ni se modificaron módulos M1, M3, M4 o M5; el perfil principal sigue siendo CommerceAI.

## 9. Cierre de Fase 2 y siguiente revisión

Tras la aprobación de M2, se registraron localmente las Fases 0 y 1 y se integró M5. `/smartretail/documentos` y `/api/smartretail/v1/documentos` sirven texto libre y extractos curados de INEI y PRODUCE. El diagnóstico léxico favoreció Lead-k; las tres técnicas están disponibles y TextRank + MMR es el predeterminado provisional por diseño, sin declarar superioridad semántica ni validación independiente. Repo sin datos originales ni corpus. Ver [M5](smartretail/documentos.md) para reproducibilidad, límites y rúbrica humana.

**Punto de control:** M5 cerrado en `3c73b24` tras probar selección de técnica y ambas modalidades. La revisión humana sigue pendiente.

## 10. Cierre de Fase 3 y siguiente revisión

M1 añade `/smartretail/estimacion` y su API de referencia transversal. ENAHO 2024 eligió Ridge en log1p dentro del margen de simplicidad; ENAHO 2025 pasó la compuerta retrospectiva sin ser prueba independiente. Se mantienen límites de soporte y avisos por el sesgo fuerte en ventas altas. Ver [M1](smartretail/estimacion.md) para la preparación compartida de ENAHO y su futura reutilización sin iniciar M4.

**Punto de control:** M1 cerrado en `a93fd53` tras la aprobación de su alcance académico y verificación de las pruebas pertinentes.

## 11. Cierre de Fase 4 y siguiente revisión

`/smartretail/perfiles` sirve agregados verificados de ENAHO 2024 y 2025. El protocolo seleccionó K-Means con dos grupos, dominados por diferencias de antigüedad y continuidad. No se exige venta declarada válida ni el soporte de M1. Aunque el remuestreo base fue estable, peso categórico doble y retirada del lugar alteraron la partición; no se afirman tipos naturales, asignación individual ni estabilidad longitudinal. Ver [M4](smartretail/perfiles.md).

**Punto de control:** M4 cerrado en `256cbba` tras su aprobación y verificación.

## 12. Cierre de Fase 5 y siguiente revisión

M3 añade `/smartretail/catalogacion` con ocho categorías visuales delimitadas, MobileNetV2 parcial seleccionado en validación, TorchScript verificado en CPU y revisión manual. La prueba oficial ya era conocida; no se afirma validez externa peruana. Se aisló la pareja Torch/torchvision de entrenamiento y se preservó el clasificador histórico. Ver [M3](smartretail/catalogacion.md) para taxonomía, matriz y limitaciones.

**Punto de control:** M3 aprobado y cerrado localmente en `324fbde` antes de los cambios de integración.

## 13. Fase 6: integración de SmartRetail Perú

La ruta `/` sirve el inicio de SmartRetail Perú; `/smartretail` redirige allí. El menú da acceso a los cinco módulos, cuyos contratos se conservan. El dashboard histórico se consulta en `/commerceai`. La [documentación de integración](smartretail/integracion.md) registra rutas, verificaciones de disponibilidad, indicadores, ejecución y regresiones.

**Punto de parada:** integración incorporada a `main` local en `d4648ac`. La validación de instalación, los manuales finales y el informe académico quedan para fases posteriores.
