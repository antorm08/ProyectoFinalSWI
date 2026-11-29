# Módulo 1 - Evaluación del monto de órdenes en PERÚ COMPRAS

> Registro de la decisión original. El binario congelado se reutiliza ahora en un [simulador académico retrospectivo](modulo1_peru_demo.md), sin habilitar un uso operativo ni cambiar la evaluación descrita aquí.

**Decisión: candidato offline, no integrado.** Para la prueba retrospectiva de 2025, `HistGradientBoostingRegressor` obtuvo un MAE de **S/ 17 757,08** frente a **S/ 17 718,41** de la mediana histórica de familia y entidad. El modelo perdió en 9 de 12 meses y subestimó fuertemente las órdenes de la cola. No se creó una pantalla que solicite datos y devuelva un importe poco defendible.

**Base:** rama `feature/peru-prediccion-montos`, desde `main` en `0b8d10e`. Alcance: solo M1. Véanse la [hoja de ruta](plan_adaptacion_commerceai_peru.md), la [auditoría](auditoria_dataset_peru_compras.md) y el [informe de los experimentos independientes](adaptacion_peru_compras.md).

## 1. Decisión que se buscaba apoyar

Un analista de abastecimiento o presupuesto de una entidad pública, **antes de solicitar o conocer la cotización**, podría consultar el orden de magnitud de **una futura orden** si ya sabe qué familia de bienes necesita y para qué entidad. La decisión sería si requiere reunir antecedentes adicionales o iniciar una consulta de mercado para planificar. La respuesta no es un precio unitario, presupuesto oficial, cotización, gasto ejecutado, predicción de entrega ni señal de sobreprecio.

El objetivo supervisado es `TOTAL` de una orden formalizada, en soles (`total_centimos / 100`). Esto permite medir **retrospectivamente** la orden que efectivamente observamos; **no** implica que el dataset represente requerimientos previos ni que la familia planeada coincida siempre con la formalizada. Faltan fecha y versión del requerimiento, cantidad, unidades, composición por ítem, marcas/modelos, precios unitarios, distribución del envío y cotizaciones fechadas. El universo son los Catálogos Electrónicos de Acuerdos Marco: solo órdenes que llegaron a formalizarse; no todas las compras públicas ni la demanda insatisfecha. Una orden desde cero con el mismo par familia–entidad puede ser radicalmente distinta.

## 2. Datos y exploración

[`ml/peru/montos.py`](../ml/peru/montos.py) reutiliza `verified_data()` de [`ml/peru/data.py`](../ml/peru/data.py). La preparación verificó el manifiesto y regeneró una corrida local de **448 009 órdenes únicas**, **48 lotes**, **33 familias descriptivas**, **3 556 RUC de proveedor** y **2 299 de entidad**. RUC como texto de 11 dígitos; sin vacíos en los campos leídos por M1. Las tres columnas de fecha incluyeron **7 880** valores en formato día/mes/año, exclusivamente en junio de 2024. El mes tipado de formalización coincide con el lote en todas las órdenes. Total conciliado: **759 341 840 943 céntimos**. No se recortaron extremos ni se excluyeron estados de la población objetivo; solo se posponen lotes no disponibles para cada ajuste.

Primero se hizo EDA con importes 2022–2024; los importes de 2025 se perfilaron después de guardar la selección. Los totales globales posteriores se dan como descripción, no criterio de selección.

| Población | Órdenes | Media S/ | Mediana S/ | P95 S/ | P99 S/ |
|---|---:|---:|---:|---:|---:|
| Desarrollo 2022–2024 | 356 899 | 16 291,81 | 2 616,89 | 49 393,65 | 200 841,41 |
| Prueba 2025 | 91 110 | 19 524,61 | 3 014,60 | 54 453,73 | 234 773,45 |
| Total 2022–2025 | 448 009 | 16 949,25 | 2 691,34 | 50 331,72 | 208 172,56 |

Rango completo de **S/ 0,05 a S/ 44 580 302,67**; P25 **S/ 1 062,00**, P75 **S/ 8 137,63**. Mediana por año 2022/23/24: **S/ 1 941,11 / 3 039,61 / 3 073,22**. Es un cambio de distribución observado, no prueba de inflación ni causalidad. En desarrollo el P25–P75 de útiles de escritorio fue **S/ 531,00–3 902,96** y el de computadoras, portátiles y escáneres **S/ 4 771,16–30 848,83**: incluso una familia conocida es una señal de contexto débil para estimar un pedido específico. Cinco ejemplos de familias escasas en desarrollo tenían 1, 4, 7, 8 y 13 órdenes; no hay fundamento para estimarlas como grupos independientes. La normalización de espacios y de códigos de acuerdo no convierte las familias en SKU ni resuelve cambios de catálogo.

En 2022–2024, las medianas fueron **S/ 2 453,96** para compra ordinaria (333 521 órdenes) y **S/ 20 727,95** para Gran Compra (23 378). En 2025 fueron **S/ 2 832,00** y **S/ 12 950,92**; las 7 428 observaciones de Gran Compra cubren una cola mucho mayor que las 83 682 ordinarias. Son órdenes según la etiqueta observada en el archivo, no valores de corte regulatorios. En todo el dataset, los diez proveedores con mayor volumen concentran **5,90 %** de las órdenes; las diez entidades de mayor volumen, **10,79 %**. Por monto, los respectivos top 10 concentran **17,64 %** y **14,74 %**. Hay **253 proveedores** y **73 entidades** con una sola orden en el período. La abundancia de filas no produce antecedentes abundantes para todos los pares.

## 3. Variables y controles de fuga

| Campo | Uso | Motivo |
|---|---|---|
| `familia` | Predictor candidato y seleccionado | Familia descriptiva comparable si el analista conoce el bien que necesita. No se ha verificado la coincidencia entre requerimiento planeado y orden final. |
| `ruc_entidad` | Predictor seleccionado | Identifica a la compradora y puede conocerse de antemano. No equivale a presupuesto ni a histórico completo de esa entidad. |
| `total_centimos` | Etiqueta en PEN; construir medianas solo desde entrenamiento | Ni `y` ni `total_centimos` entran a HGB. No se usó codificación basada en la etiqueta. |
| `formalizacion`, `mes_origen`, `ultimo_proceso` del lote | Partición y auditoría, nunca predictores | No conocemos anticipadamente la fecha real de formalización. La fecha de proceso no es de publicación. |
| `procedimiento` | Estratificación de EDA y error, y comparación **condicional retrospectiva** separada | El CSV no demuestra que se supiera antes del importe. No entra en HGB, selección, criterio de integración ni salidas de inferencia. |
| `orden`, `ruc_proveedor` | Control de unicidad, trazabilidad/participación local | No se usa referencia de orden (puede codificar información) ni adjudicatario (podría no conocerse). |
| `SUB_TOTAL`, `IGV`, estado, último estado, documentos, importe cotizado, precios de la orden final, fechas reales, archivos y URLs | Descartados como predictores | Pueden reconstruir el objetivo, anticipar resultado o revelar contexto posterior. M1 ni siquiera carga subtotal o IGV; la conciliación sucede en el derivado compartido. |

La lista blanca del pipeline admite **solo** familia o familia + entidad. Se codifican ambas como categóricas nativas de HGB con `OrdinalEncoder` ajustado dentro de cada corte: agrupa frecuencias inferiores a 50 y limita a 128 categorías codificadas por campo. Una entidad no vista va a `NaN` y el árbol sigue su rama de faltantes; una familia no vista usa la mediana global histórica como reserva **solo para evaluar todas las órdenes**, no como respuesta web de compra nueva. En 2025 hubo **4 252** órdenes de familias nuevas y **325** de entidades nuevas frente al ajuste congelado; no se eliminaron de la prueba. El baseline de pares exige 30 antecedentes: si falta el par, baja a familia con mínimo 30, y de ahí a global.

Antes de un piloto transaccional, verificar en registros fechados quién conoce familia, entidad y, si corresponde, volumen antes de cotizar. El CSV no permite certificar esa disponibilidad punto por punto. Si se obtienen cantidades o cotizaciones **anteriores**, evaluar únicamente columnas disponibles al instante de consulta, nunca componentes de la orden final.

## 4. Diseño de validación y entrenamiento

Ventanas de validación expansiva por trimestre de 2024. En cada origen se admiten únicamente filas formalizadas antes del origen cuyo lote completo satisfaga `max(FECHA_PROCESO del lote) + 30 días < origen`, a medianoche. El retardo es una simulación conservadora, **no** una medición de publicación. Una orden incluida en una evaluación anterior solo puede pasar a un ajuste posterior si ya cumple esa regla. En prueba se ajustó **una sola vez** con información disponible al 1 de enero de 2025 y se congelaron parámetros y modelo para todo el año. No se utilizaron etiquetas de 2025 para seleccionar/reestimar el candidato ni elegir el baseline. Esto no es validación en tiempo real.

| Origen / ventana evaluada | Ajuste | Evaluación | Filas previas no disponibles | Último lote admitido |
|---|---:|---:|---:|---|
| 2024-01-01 / T1 | 243 334 | 16 600 | 10 664 | 2023-11 |
| 2024-04-01 / T2 | 260 466 | 33 806 | 10 132 | 2024-02 |
| 2024-07-01 / T3 | 284 452 | 23 840 | 19 952 | 2024-04 |
| 2024-10-01 / T4 | 312 438 | 28 655 | 15 806 | 2024-07 |
| 2025-01-01 / 2025 completo | **347 602** | **91 110** | **9 297** | **2024-11** |

Evaluación total de desarrollo: **102 901** órdenes (cada una una vez); los conjuntos de ajuste se solapan, no se suman. En el corte final, las 9 297 previas no disponibles son diciembre de 2024: no es un filtro de calidad ni de importe.

Preconfiguración de HGB: `loss="absolute_error"`, `max_iter=100`, `learning_rate=0.08`, `max_leaf_nodes=15`, `min_samples_leaf=100`, `l2_regularization=2`, `early_stopping=False`, `random_state=42`. Se compararon familia sola y familia + entidad, cada una en PEN directo y con `log1p(TOTAL)`; se aplicó `expm1` al retornar a PEN. La pérdida absoluta busca un punto cercano a la mediana condicional, no el valor medio presupuestal. La selección por MAE de desarrollo agrupado quedó escrita en `seleccion_previa_2025.json` antes de puntuar la prueba:

| Pipeline / referencia admisible | MAE desarrollo S/ |
|---|---:|
| Mediana global | 17 483,84 |
| Mediana por familia | 17 034,58 |
| **Mediana familia–entidad** | **16 801,05** |
| HGB familia, PEN | 17 032,58 |
| HGB familia, `log1p` | 17 032,65 |
| HGB familia + entidad, PEN | 16 915,17 |
| **HGB familia + entidad, `log1p` (candidato)** | **16 908,93** |

Medianas calculadas **solo** con el ajuste de su origen, sin consultar `TOTAL` de los casos evaluados. Se calculó adicionalmente la mediana histórica familia–procedimiento, con respaldo familia/global, **condicionada a la etiqueta observada** de cada caso. Es un diagnóstico no admisible (no se guarda como serie de predicciones ni se usa para seleccionar o servir); su propósito es medir cuánto cambiaría la comparación si se conociera un dato que el registro no demuestra disponible.

## 5. Evaluación retrospectiva final

| Método | MAE S/ | RMSE S/ | MedAE S/ | R² | WAPE |
|---|---:|---:|---:|---:|---:|
| Mediana global | 18 205,40 | 217 134,27 | 1 992,65 | −0,00612 | 93,24 % |
| Mediana familia | 17 830,91 | 216 830,60 | **1 792,36** | −0,00331 | 91,33 % |
| **Mediana familia–entidad** | **17 718,41** | **216 113,54** | 1 998,86 | 0,00332 | **90,75 %** |
| **HGB familia + entidad, `log1p`** | **17 757,08** | **216 580,66** | **1 856,82** | **−0,00100** | **90,95 %** |
| Familia–procedimiento observado (**no admisible**) | 16 972,31 | 213 119,90 | 1 835,08 | 0,03074 | 86,93 % |

MAE y RMSE son errores absolutos en soles; MedAE describe el error absoluto mediano, **no** un máximo ni un intervalo por orden. WAPE es `Σ|error| / Σreal`; no es el promedio de porcentajes por orden, y está influido por montos altos. No se usó MAPE por montos cercanos a cero. R² cercano a cero/negativo indica escasa explicación de la variación bajo ese criterio (cuadrático); no es porcentaje de precisión de la estimación.

HGB fue **0,22 % peor** que el baseline fijado en MAE; lo superó en **3/12 meses** (enero, noviembre y diciembre). Su MedAE baja frente al baseline de pares, pero no mejora frente a la mediana de familia sola y no compensa la insuficiencia global. Sesgo medio `estimado − real` de **−S/ 16 034,00**. No se atribuye causalidad ni se afirma que la diferencia de S/ 38,68 sea estadísticamente significativa: basta para concluir que no se demostró mejora bajo el protocolo.

| Subgrupo real de prueba | Órdenes | MAE HGB S/ | MAE mediana familia–entidad S/ |
|---|---:|---:|---:|
| Compra ordinaria | 83 682 | 6 466,82 | 6 501,02 |
| Gran Compra | 7 428 | 144 950,40 | 144 090,65 |
| Hasta P95 del ajuste (S/ 48 730,68) | 86 053 | 4 792,74 | 4 984,42 |
| P95–P99 del ajuste (hasta S/ 197 204,40) | 3 953 | 83 282,91 | 80 331,28 |
| Por encima de P99 del ajuste | 1 104 | 793 660,08 | 786 095,97 |

En la última fila el error de HGB fue siempre hacia abajo (sesgo **−S/ 793 660,08**). Por familia, MAE HGB para útiles **S/ 7 618,18**, impresoras **S/ 9 805,91**, limpieza **S/ 6 853,56**, computadoras **S/ 93 789,10**. La familia de accesorios domésticos y bienes para usos diversos, sin antecedentes en el ajuste, tiene MAE **S/ 26 861,87** con la reserva global. La diferencia en escala y la cola explican por qué los errores agregados son mucho mayores que la MedAE. Los cortes por procedimiento y cola son retrospectivos: elegir el modelo según el monto real de una orden futura sería fuga. `errores_familia.csv`, `errores_procedimiento.csv`, `errores_cola.csv` y `errores_mes.csv` detallan todos los grupos y métodos.

**Importancia por permutación** en validación T4 de 2024, 5 repeticiones, métrica MAE: permutar familia aumentó el MAE en **S/ 1 190,88** (desviación S/ 10,41); permutar entidad, **S/ 246,39** (S/ 6,96). Familia aporta más señal que entidad a **este** modelo; la permutación rompe correlaciones y no prueba causalidad. Entidad puede ayudar a distinguir contexto si es conocida, pero no hay evidencia para exigirla en la interfaz. No solicitar procedimiento, fecha real, proveedor ni cotización final.

## 6. Puerta de integración y alternativas

Antes de puntuar 2025 se fijó una mejora práctica mínima de MAE del 5 % frente al baseline de desarrollo, no perder ante otros baselines admisibles y ganar al menos 8 de 12 meses. Adicionalmente se requiere evidencia de utilidad/inputs en el punto real de decisión. Resultado: **no se cumple ninguno de esos criterios**. La recarga reproduce los importes del backtest, pero eso no valida su conveniencia comercial. **No hay endpoint ni vista nuevos** y no se publica el binario experimental como artefacto de servicio. Los contratos de ETA originales siguen vigentes: `POST /api/delay/predict-duration` y `POST /api/delay/predict`, vista `/retrasos` y binario Olist intactos.

| Alternativa en el mismo problema | Evidencia y decisión |
|---|---|
| **Contexto histórico de órdenes comparables**: tamaño de muestra, mediana y cuartiles por familia, período y fuente. | Se midió en 2025 la referencia P25–P75 calculada en ajuste: disponible en **86 858/91 110** órdenes; abarcó retrospectivamente **52,15 %** de las que tenían referencia, con anchura mediana **S/ 5 065,16**. Son cuartiles descriptivos, **no un intervalo predictivo** ni sustituyen el requisito de ML supervisado. Es una evidencia más honesta para discusión presupuestal que un importe HGB. |
| **Predicción supervisada de monto al disponer del requerimiento**: monto de una canasta con unidades y cantidades previamente conocidas. | Más próximo a un presupuesto útil, pero bloqueado: conseguir registros CEAM/enlaces institucionales con ficha/ítems, cantidades, especificaciones y cuándo estuvieron disponibles, más historial de cotizaciones o requerimientos. Verificar claves, vigencia y derechos; no usar PDF de orden definitiva como input. |
| **Probabilidad de superar un umbral presupuestal definido antes de comprar.** | Candidato supervisado de clasificación para priorizar revisión, no para declarar sobreprecio. Haría falta un umbral real acordado con el usuario, costes de las alertas, evidencia de que accionar es útil y la misma evaluación sin fuga. No se eligió un umbral en 2025 ni se anunció rendimiento de un clasificador no entrenado. |

Una demo académica hoy puede reproducir la evaluación, proyectar el gráfico y mostrar el baseline vencedor, **sin emitir cotizaciones**. Si un experimento posterior supera una nueva evaluación y valida inputs, separar `/api/peru/v1/montos/estimar` y `/peru/montos` de ETA, con Pydantic estricto para campos aprobados, catálogo del snapshot, resultado `PEN`, versión y huella verificada del binario, métricas retrospectivas y errores `422/503`; no mostrar bandas no calibradas. El frontend no debe solicitar procedimiento sin evidencia de disponibilidad ni sustituir el servicio por un fallback de Olist. Para una nueva selección de M1 reservar una ventana distinta de 2025, sin cambiar retrospectivamente los resultados de M2 o M4.

## 7. Reproducción y artefactos

En la raíz, con el mismo dataset local, Python 3.12.10, Pandas 3.1.1, NumPy 2.5.5, scikit-learn 1.9.1, joblib/threadpoolctl y Matplotlib (incluido en las dependencias de ML):

```powershell
$py = 'backend/.venv/Scripts/python.exe'
$run = 'm1_montos_ejemplo'
& $py -m ml.peru.data --run $run
& $py -m ml.peru.montos --run $run --eda
& $py -m ml.peru.montos --run $run
$env:COMMERCEAI_MONTOS_RUN = $run
& $py -m unittest ml.tests.test_peru_montos -v
```

Usar un identificador nuevo en cada repetición. Resultados de referencia: `data/peru_compras/m1_montos_v1/montos/`, ignorados por Git; ningún CSV pesado ni modelo se añade al repositorio.

| Artefacto | Uso |
|---|---|
| `eda_desarrollo.json`, `seleccion_previa_2025.json` | EDA anterior al ajuste y especificación fijada con 2024. |
| `candidato_offline.joblib` | Pipeline ajustado hasta el corte de prueba y reserva global; SHA-256 `30a7d84285c5d8cb7a4f4869fafe617de5d0a500ec988d5432bed9ae8584307f`. No instalar en el backend. |
| `predicciones_2025.csv.gz`, `errores_*.csv`, `metricas.json` | Predicciones locales por orden de los métodos admisibles, errores agregados, resultados y hashes. No subir el archivo por orden. |
| `diagnosticos_2025.png` | Para exposición: real vs. estimado en log, distribución de errores con signo y MAE por mes frente al baseline. Las escalas están rotuladas; la diagonal del primer panel es igualdad, no una garantía. |

**Verificación ejecutada:** 22 pruebas Python aprobadas (6 de M1 en [`test_peru_montos.py`](../ml/tests/test_peru_montos.py) y 16 pruebas de regresión y API del ETA histórico). Las de M1 comprueban integridad y parseo, lista blanca, aislamiento temporal, falta de dependencia de las etiquetas de prueba, reserva para desconocidos, recarga y reentrenamiento determinista, y conciliación de métricas. La corrida separada `m1_repro_v1` reprodujo exactamente los manifiestos de datos y métricas, y las huellas de las nueve salidas registradas, incluido el candidato. Los 48 originales y el consolidado conservan los SHA-256 del manifiesto. `npm run build` pasó con aviso de tamaño de un paquete. Las pruebas de API/React/Playwright de montos no aplican porque no se integró; la suite histórica no acredita una pantalla peruana.
