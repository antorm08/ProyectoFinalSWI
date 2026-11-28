# Auditoría del dataset de órdenes de PERÚ COMPRAS (2022–2025)

**Alcance:** archivos de `commerceai_peru_consolidacion/` y revisión en solo lectura de los cinco módulos de CommerceAI. No se entrenaron modelos ni se modificaron los CSV, el consolidador, los modelos, el frontend o el backend.

## 1. Dictamen

- **448 009 órdenes electrónicas únicas**, en **48 archivos mensuales**, de enero de 2022 a diciembre de 2025. Las 448 009 filas del consolidado coinciden, en orden y contenido, con los originales después del recorte de espacios exteriores que aplica el consolidador. No se detectaron duplicados ni pérdidas de filas.
- Las **7 880 advertencias `mes_fecha_diferente` (1,76 %)** son falsos positivos de un control que compara texto. Junio de 2024 usa un formato de fecha diferente. Después de interpretar ambos formatos, **0 órdenes tienen un mes de formalización distinto del archivo que las contiene**.
- **SARIMAX** para volumen de órdenes formalizadas y **K-Means** para perfiles de actividad de proveedores pueden desarrollarse a partir del CSV. También es viable **Gradient Boosting** si se cambia el objetivo a estimar el monto de una orden para planificación, no su tiempo de entrega.
- **ETA de entrega** necesita un registro peruano de recepciones efectivas. **CNN** necesita imágenes de productos con etiquetas. **TextRank** necesita un corpus documental: puede empezar por los PDF oficiales enlazados en el CSV, pero no por las descripciones de estado.

El universo es el de **órdenes formalizadas por los Catálogos Electrónicos de Acuerdos Marco** de PERÚ COMPRAS, no el de todas las compras públicas del país. No incluye solicitudes que no llegaron a formalizarse, inventarios ni demanda insatisfecha. La presencia de los 48 archivos acredita continuidad de los reportes en el paquete, no exhaustividad frente a la plataforma transaccional.

## 2. Integridad, estructura y tipos

Se leyó el universo completo con Python 3.12.10, `csv.reader` estricto y Pandas 3.0.3. Se recalcularon SHA-256, se cotejaron las filas del consolidado contra sus archivos fuente y se perfiló cada campo como texto antes de tiparlo. Faltante significa campo vacío después de recortar espacios; el cero de `IGV` no se trató como faltante. Las cardinalidades de la tabla excluyen vacíos y se cuentan antes de normalizar formatos o categorías.

| Control | Resultado |
|---|---|
| Entradas mensuales | 48 CSV, uno por mes, sin archivos mensuales adicionales. Los 48 hashes y conteos coinciden con el [manifiesto local](../commerceai_peru_consolidacion/salidas/manifiesto_consolidacion.json). Se excluyó la salida `PARCIAL`, que no es una fuente adicional. |
| Estructura física | Los 48 originales tienen las mismas 19 columnas en el mismo orden y usan `;`. Cero filas de ancho incorrecto, vacías o con campos multilínea. 47 originales son Windows-1252; marzo de 2024 es UTF-8 sin BOM. |
| Transformación | El consolidado tiene 21 columnas (19 originales + `FUENTE_MES` y `FUENTE_ARCHIVO`), UTF-8 con BOM y delimitador `;`. Hay valores con espacios exteriores, especialmente en marzo de 2024; con el recorte aplicado, no hubo diferencias al cotejar las 448 009 filas. |
| Huella del consolidado completo | 245 199 769 bytes; SHA-256 `658d83a544b5f7871f490faa6afda9036b9dcc6d592866bcfb430707a90332ec`, igual al manifiesto. |
| Contraste con el portal | Se consultaron los metadatos y el diccionario oficial. El CSV oficial de junio de 2024 descargado para contrastar el hallazgo coincide byte a byte con el local (SHA-256 `1e4bd2a9255e88ff7087a3b8e31a0454b20c2a04ca932b5c4aad29fa3be47376`). Los otros 47 hashes se verificaron contra el manifiesto local, no contra nuevas descargas. |

| Columna | Tipo analítico recomendado | Vacíos | Valores distintos |
|---|---|---:|---:|
| `FUENTE_MES` | Período mensual (`YYYY-MM`) | 0 | 48 |
| `FUENTE_ARCHIVO` | Cadena de procedencia | 0 | 48 |
| `FECHA_PROCESO` | Fecha y hora de generación de la información | 0 | 111 |
| `RUC_PROVEEDOR` | Cadena identificadora de 11 dígitos | 0 | 3 556 |
| `PROVEEDOR` | Cadena (razón social observada) | 0 | 3 577 |
| `RUC_ENTIDAD` | Cadena identificadora de 11 dígitos | 0 | 2 299 |
| `ENTIDAD` | Cadena (nombre observado) | 0 | 3 203 |
| `TIPO_PROCEDIMIENTO` | Categoría | 0 | 2 |
| `ORDEN_ELECTRÓNICA` | Cadena, clave observada de orden | 0 | 448 009 |
| `ORDEN_ELECTRÓNICA_GENERADA` | URL de la orden electrónica | 0 | 448 009 |
| `ESTADO_ORDEN_ELECTRÓNICA` | Categoría; estado observado al generar el archivo | 0 | 5 |
| `DOCUMENTO_ESTADO_OCAM` | URL de sustento, opcional | 445 245 (99,38 %) | 2 764 |
| `FECHA_FORMALIZACIÓN` | Fecha y hora de aceptación de la orden | 0 | 70 237 |
| `FECHA_ÚLTIMO_ESTADO` | Fecha y hora del estado observado | 0 | 113 041 |
| `SUB_TOTAL` | Importe decimal en soles, incluye envío según el diccionario | 0 | 240 344 |
| `IGV` | Importe decimal en soles | 0 | 168 943 |
| `TOTAL` | Importe decimal en soles | 0 | 247 435 |
| `ORDEN_DIGITALIZADA` | URL de la orden digitalizada por la entidad | 0 | 448 009 |
| `DESCRIPCIÓN_ESTADO` | Texto administrativo breve, opcional | 361 435 (80,68 %) | 4 |
| `DESCRIPCIÓN_CESIÓN_DERECHOS` | Texto opcional | 448 009 (100 %) | 0 |
| `ACUERDO_MARCO` | Etiqueta de acuerdo o familia; conservar texto original | 0 | 72 |

### Unicidad, inconsistencias y cambios de formato

- **0 duplicados** tanto en las 21 columnas como al quitar procedencia, incluso retirando también `FECHA_PROCESO`. Hay **0 repeticiones** del código `ORDEN_ELECTRÓNICA`, del `ID_OrdenCompra` en la URL generada y de la URL digitalizada. Esto no detecta compras de negocio distintas que correspondan a un mismo requerimiento: no hay ID de requerimiento ni líneas de producto.
- **RUC válidos estructuralmente**: los dos campos contienen 11 dígitos en todas las filas y todos los valores distintos pasan la comprobación del dígito de control. Esto no acredita vigencia ni identidad registral. **21 RUC de proveedor** y **937 RUC de entidad** tienen más de un nombre observado; **28 nombres de entidad** pertenecen a más de un RUC. Usar RUC para agrupar y un maestro que conserve alias/unidades ejecutoras para presentar resultados. No fusionar entidades por similitud de nombre.
- **Cronología interna:** en las 448 009 filas se cumple `FECHA_FORMALIZACIÓN ≤ FECHA_ÚLTIMO_ESTADO < FECHA_PROCESO`; 54 055 tienen formalización y último estado con la misma marca temporal. `FECHA_ÚLTIMO_ESTADO` va del 04/01/2022 al 31/12/2025; su mes difiere del de origen en 24 843 filas, sin que esto indique un error en el mes de formalización. La mediana desde formalización hasta último estado es de **19,4 minutos**; para `PAGADA`, **18,1 días**. Son tiempos administrativos observados, no tiempos de recepción.
- **Diferencias con el diccionario oficial:** los archivos usan siempre `DOCUMENTO_ESTADO_OCAM`, frente a `DOCUMENTO_ESTADO` en el diccionario. Las fechas no tienen un solo formato como sugiere el diccionario. Los importes usan punto decimal con hasta dos decimales: por ejemplo, `TOTAL` tiene 445 869 valores de dos decimales, 1 438 de uno y 702 enteros. Se recomienda tipar importes en céntimos enteros o `Decimal`, no como texto ni `float` para conciliaciones.
- **Deriva de contenido:** cambian el formato de fechas, la codificación y la forma de expresar `ACUERDO_MARCO`, aunque no cambia la cabecera. También cambian la frecuencia de estados y el patrón de días de formalización; no asumir que los reportes son comparables sin revisar estas diferencias.

## 3. Causa de `mes_fecha_diferente`

El [consolidador](../commerceai_peru_consolidacion/consolidar_peru_compras.py#L139-L146) toma los primeros siete caracteres de **`FECHA_FORMALIZACIÓN`** y los compara con `mon`, el mes `YYYY-MM` asociado al archivo por su nombre y exportado como `FUENTE_MES`. **No compara** `FECHA_PROCESO` ni `FECHA_ÚLTIMO_ESTADO`.

| Control | Resultado |
|---|---:|
| Formato `YYYY-MM-DD HH:MM:SS` en los otros 47 archivos | 440 129 filas |
| Formato `D/MM/YYYY HH:MM` o `DD/MM/YYYY HH:MM` en `ReportePCBienes202406.csv` | 7 880 filas, en los tres campos de fecha |
| Advertencias de la comparación textual | 7 880; el 100 % de junio de 2024, ninguna en otro mes |
| Fechas inválidas después de interpretar ambos formatos | 0, en cada uno de los tres campos |
| Órdenes con mes formalizado anterior, posterior o fuera del período esperado | 0 |

Ejemplo observado: `OCAM-2024-875-301-0`, `FUENTE_MES = 2024-06`, `FECHA_FORMALIZACIÓN = 30/06/2024 23:05`. El prefijo `30/06/2` no coincide como texto, pero la fecha se formalizó en **junio**. El `FECHA_PROCESO = 1/07/2024 08:00` de este archivo sí cae legítimamente en **julio**: según el diccionario, es la generación de la información, no la formalización ni la fecha en que el archivo se hizo público. De hecho, `FECHA_PROCESO` cae en el mes siguiente al archivo para **421 811** órdenes y entre dos y cuatro meses después para **26 198**, todas de enero a marzo de 2022.

**Decisión:** conservar las 7 880 filas, no imputar fechas ni cambiarlas en los CSV. Implementar en el futuro una capa derivada que reconozca ambos formatos y compare el mes de la fecha ya interpretada. Separar alertas de fecha inválida de discrepancias reales de período. Un parser limitado al formato ISO eliminaría todo junio de 2024, incluidas órdenes por **S/ 133 387 132,59**, o simularía un cero mensual.

## 4. Distribución temporal

Los conteos por `FUENTE_MES` y por mes de `FECHA_FORMALIZACIÓN` son **idénticos en los 48 meses**, no solo en los totales anuales. Se incluyen todos los estados observados.

| Mes | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|
| Enero | 1 113 | 660 | 752 | 789 |
| Febrero | 8 339 | 6 410 | 5 716 | 5 249 |
| Marzo | 16 746 | 13 088 | 10 132 | 11 250 |
| Abril | 13 311 | 10 257 | 13 854 | 10 999 |
| Mayo | 14 392 | 12 266 | 12 072 | 8 090 |
| Junio | 12 035 | 10 473 | 7 880 | 9 693 |
| Julio | 13 072 | 10 289 | 8 034 | 8 207 |
| Agosto | 13 220 | 10 409 | 7 595 | 7 439 |
| Septiembre | 13 403 | 9 789 | 8 211 | 7 793 |
| Octubre | 11 458 | 10 906 | 9 291 | 8 112 |
| Noviembre | 11 520 | 11 414 | 10 067 | 7 987 |
| Diciembre | 8 764 | 10 664 | 9 297 | 5 502 |
| **Total** | **137 373** | **116 625** | **102 901** | **91 110** |

| Año | Variación interanual de órdenes | RUC de proveedor observados | RUC de entidad observados | Suma de `TOTAL` (S/) | Estado `PAGADA` al generar el reporte |
|---|---:|---:|---:|---:|---:|
| 2022 | — | 2 097 | 1 902 | 1 994 648 778,35 | 45 057 (32,80 %) |
| 2023 | −15,10 % | 2 170 | 1 887 | 1 885 319 292,87 | 21 659 (18,57 %) |
| 2024 | −11,77 % | 2 317 | 1 828 | 1 934 563 063,65 | 12 458 (12,11 %) |
| 2025 | −11,46 % | 1 693 | 1 836 | 1 778 887 274,56 | 9 834 (10,79 %) |

- **Volumen:** marzo de 2022 es el máximo (16 746); enero de 2023, el mínimo (660). Enero es el mes de menor volumen en los cuatro años. El volumen de 2025 es **33,68 % menor** que el de 2022 en esta fuente. No atribuir la caída a menos necesidades del Estado o a una regla específica sin contrastar cobertura, composición y cambios del canal.
- **Serie diaria:** entre el 01/01/2022 y el 31/12/2025 hay **1 461 días calendario**, **1 139 con órdenes** y **322 sin registros**. Por año, los días sin registros son **123, 121, 61 y 17**. No hubo órdenes de fin de semana en 2022 ni 2023; en 2024 hubo **595** (primera el 29/06) y en 2025, **965**. El pico diario fue **1 315** órdenes el **16/06/2023**. Un día sin filas no prueba una falla de extracción ni ausencia de necesidad: validar calendario y prácticas de registro antes de tratarlo como cero operativo.
- **Estado y maduración:** `FECHA_PROCESO` es posterior a formalización en las 448 009 filas, con mediana de **17,6 días** y máximo de **128,5 días**. Los archivos dejan ver el estado en cortes de distinta madurez, no el historial completo ni el desenlace final. Las diferencias de porcentaje `PAGADA` entre años no demuestran caída en la puntualidad de pago.

## 5. Montos, participantes y categorías

### Montos y estados

La suma nominal de `TOTAL` es **S/ 7 593 418 409,43**: **S/ 6 468 370 129,04** de `SUB_TOTAL` y **S/ 1 125 048 280,39** de `IGV`. En las **448 009 filas** se cumple `SUB_TOTAL + IGV = TOTAL` al céntimo. No hay importes negativos ni totales cero; **17 361 órdenes (3,88 %)** tienen `IGV = 0`. No imputar 18 % ni inferir el motivo tributario sin evidencia. La suma de `TOTAL` es **monto registrado de las órdenes**, no gasto ejecutado, desembolso ni ingreso cobrado; incluye estados resueltos y nulos.

| Distribución de `TOTAL` | S/ |
|---|---:|
| Mínimo | 0,05 |
| P25 | 1 062,00 |
| Mediana | 2 691,34 |
| P75 | 8 137,63 |
| P95 | 50 331,72 |
| P99 | 208 172,56 |
| Media | 16 949,25 |
| Máximo | 44 580 302,67 |

El máximo es `OCAM-2024-831-14-0` (abril de 2024, computadoras, Gran Compra, `ACEPTADA`). La cola es pronunciada; no eliminar extremos solo por tamaño. Verificar muestras de órdenes pequeñas y grandes y evaluar los modelos por procedimiento además del agregado:

| Procedimiento | Órdenes | Mediana (S/) | Suma de `TOTAL` (S/) |
|---|---:|---:|---:|
| Compra ordinaria | 417 203 | 2 525,67 | 3 138 602 882,92 |
| Gran Compra | 30 806 | 18 182,09 | 4 454 815 526,51 |

Gran Compra representa **6,88 %** de las órdenes y **58,67 %** del monto. Estados observados: **358 802 `ACEPTADA`**, **89 008 `PAGADA`**, **186 `RESUELTA`**, **11 `ORDEN DE COMPRA NULA`** y **2 `ACEPTADA C/ENTREGA PENDIENTE`**. Para volumen de formalización incluir todos los estados; para perfiles monetarios, mostrar una sensibilidad con y sin las 197 órdenes `RESUELTA` o `ORDEN DE COMPRA NULA`, sin reemplazar el dato original.

### Participantes

Rankings agrupados por RUC; los nombres mostrados son los más frecuentes de cada RUC. Los rankings por número de órdenes y por suma de `TOTAL` son diferentes.

| Grupo | Mayor número de órdenes | Mayor monto registrado |
|---|---|---|
| **Proveedores (3 556 RUC)** | Trading Service M&A SRLTDA (3 551); Delta Util E.I.R.L. (3 104); Comercial Giova S.A. (2 840) | OK Computer E.I.R.L. (S/ 243,10 millones); F.P. Tecnologi & System S.A.C. (S/ 196,51 millones); Fimav Peru E.I.R.L. (S/ 165,87 millones) |
| **Entidades (2 299 RUC)** | Marina de Guerra del Perú (7 858); Seguro Social de Salud (7 020); Ejército Peruano (6 245) | Seguro Social de Salud (S/ 239,80 millones); Ministerio Público–Gerencia General (S/ 131,48 millones); Gobierno Regional Moquegua (S/ 118,76 millones) |

Los diez proveedores con más órdenes concentran **5,90 %** del volumen; los diez de mayor monto, **17,64 %** del valor. En entidades, esas participaciones son **10,79 %** y **14,74 %**, respectivamente. **253 proveedores** tienen una sola orden y **2 898** tienen al menos cinco en los cuatro años; volver a calcular la elegibilidad dentro de cada ventana de segmentación.

### Acuerdos marco como aproximación a categorías

Hay **72 etiquetas literales** de `ACUERDO_MARCO` (27, 30, 52 y 22 distintas por año), **45 códigos de acuerdo** identificables por patrón y **27 etiquetas sin código**. **151 485 órdenes (33,81 %)** no traen código: **60 375** en 2024 y **las 91 110** de 2025. El primer archivo sin códigos es junio de 2024; ningún archivo mezcla filas con y sin prefijo. Ausencia de código **no** equivale a ausencia de categoría. Algunas descripciones aparecen con y sin prefijo, o con variantes de espacios y tildes.

Agrupación exploratoria: quitar el prefijo solo cuando coincide con el patrón de código conocido, colapsar espacios y agrupar por descripción exacta. Resultan **33 descripciones distintas**. Esto **no** crea una taxonomía oficial ni asigna SKU a imágenes. Ejemplos:

| Familia descriptiva | Órdenes | % de órdenes | Suma de `TOTAL` (S/) |
|---|---:|---:|---:|
| Impresoras, consumibles, repuestos y accesorios de oficina | 126 088 | 28,14 % | 1 321 100 409,33 |
| Útiles de escritorio, papeles y cartones | 122 879 | 27,43 % | 876 881 507,06 |
| Materiales e insumos de limpieza, papeles para aseo y limpieza | 46 904 | 10,47 % | 343 357 323,61 |
| Computadoras de escritorio, computadoras portátiles y escáneres | 36 174 | 8,07 % | 2 869 496 485,72 |

Mantener `ACUERDO_MARCO` original, `codigo_acuerdo` nullable y una tabla de equivalencia oficial versionada con vigencia; no asignar un acuerdo histórico específico a una etiqueta sin código por similitud. Para análisis de precios unitarios, clasificación de imágenes o abastecimiento por ítem, se necesitan fichas y líneas de orden.

## 6. Viabilidad por módulo y cambios propuestos

Se reutilizan enfoques y componentes, **no** los pesos, columnas de entrada, etiquetas ni métricas de Brasil o Fashion-MNIST como si fueran válidos para Perú. Los cambios siguientes son propuestas para una fase posterior.

### 1. Gradient Boosting: monto referencial o ETA

- **Objetivo viable con el CSV:** estimar `TOTAL` para una orden de los Catálogos en una etapa previa a conocer la cotización definitiva. Es un **monto orientativo por orden**, no un precio unitario, una promesa presupuestal ni una medición de sobreprecio.
- **Variables:** familia armonizada, tipo de procedimiento y entidad, solo si se definen en el momento de estimación; calendario conocido en ese punto; mediana, dispersión y volumen históricos de la familia y de la entidad calculados con información publicada antes del corte. Usar proveedor solo si ya es conocido y la aplicación lo requiere. La fecha real de formalización no es una característica disponible si se predice antes de conocerla.
- **Faltantes:** fecha propia de la solicitud o cotización, cantidades, unidad de medida, marca/modelo, detalle y costo de envío separado. El CSV permite evaluar un prototipo retrospectivo con fecha de formalización como aproximación al corte, no probar disponibilidad real de todas las variables en la etapa de planificación. Si el objetivo es **ETA**, faltan fecha efectiva de recepción, entregas parciales, plazo comprometido y, para mejorar el modelo, lugar de despacho/recepción e ítems. Ni `PAGADA`, ni `FECHA_ÚLTIMO_ESTADO`, ni la fecha de proceso son entrega.
- **Cambios futuros:** conservar el esquema `Pipeline` + `HistGradientBoostingRegressor` de [`ml/compare_delivery_regression.py`](../ml/compare_delivery_regression.py); adaptar a soles, familias versionadas y variables disponibles al corte. Comparar con mediana histórica por familia y procedimiento (con respaldo global), evaluar MAE/RMSE y errores en cola por segmento. Para ETA, conservar el objetivo de duración solo tras enlazar eventos de recepción verificables por orden y, cuando corresponda, por entrega; definir cómo tratar órdenes abiertas, anuladas y entregas parciales.

### 2. SARIMAX: órdenes formalizadas

- **Objetivo:** pronosticar conteo de órdenes que se formalizarán, agregado nacional del canal y por familias con volumen suficiente. No es pronóstico de pedidos iniciados, unidades de producto ni necesidades sin atender.
- **Variables:** fecha de formalización, identificador único y familia armonizada; rezagos del conteo que ya estén disponibles; calendario peruano como exógena complementaria opcional, conocido al momento de pronosticar.
- **Faltantes:** publicación exacta de cada reporte, revisiones históricas, vigencias de catálogos y reglas operativas; obtenerlos si se exige una evaluación como si el modelo hubiera operado en tiempo real. Para un pronóstico vigente, incorporar reportes posteriores a 2025. Cuatro ciclos anuales no sostienen por sí solos una especificación mensual compleja.
- **Cambios futuros:** reutilizar [`ml/demand_series.py`](../ml/demand_series.py) y [`ml/train_demand.py`](../ml/train_demand.py) para validación por orígenes sucesivos y calibración de intervalos; reconstruir la serie por formalización, no por generación. Empezar con frecuencia mensual o semanal y comparar la diaria con estacionalidad semanal solo si se valida el cambio de fines de semana. Sustituir el calendario brasileño y Black Friday de [`demand_calendar.py`](../backend/app/services/demand_calendar.py) por un calendario peruano o un modelo sin exógenas. Comparar con último período, ingenuo estacional y, en diario, promedio por día de semana; informar MAE, MASE cuando esté definido y cobertura de intervalos.

### 3. CNN: clasificación de bienes por imagen

- **Objetivo:** sugerir una categoría de catálogo cuando un analista aporta una foto de un bien; enviar a revisión manual si la foto no corresponde a clases conocidas o la confianza es baja.
- **Variables:** `ACUERDO_MARCO` aporta contexto y candidatos de taxonomía; la orden y los enlaces pueden ayudar a encontrar ítems. El CSV contiene **0 imágenes de producto, 0 URLs directas de imagen y ningún identificador de ficha a nivel de ítem como columna**. Una URL de orden digitalizada es un enlace documental, no una fotografía individual etiquetada.
- **Faltantes:** imágenes peruanas autorizadas, etiquetas verificadas, ID de ficha o SKU, relación orden–ítem–ficha y variantes representativas. Consultar el [Buscador oficial de fichas-producto](http://buscadorcatalogos.perucompras.gob.pe), enlazado por [PERÚ COMPRAS](https://www.gob.pe/perucompras); la cobertura histórica, descarga y permiso de reutilización de imágenes deben verificarse.
- **Cambios futuros:** conservar el patrón CNN de [`ml/train_products.py`](../ml/train_products.py), no el checkpoint ni las diez clases de ropa de Fashion-MNIST. Redefinir preprocesamiento, resolución, color, taxonomía y umbral de abstención; medir F1 macro y resultados por clase en fotos reales. Partir por ficha/SKU y agrupar imágenes casi idénticas antes de separar los conjuntos.

### 4. K-Means: perfiles de actividad de proveedores

- **Objetivo:** segmentar proveedores por volumen, valor y alcance comercial dentro del canal, para monitoreo de concentración y diversificación; **no** clasificar su calidad, puntualidad ni cumplimiento.
- **Variables:** por `RUC_PROVEEDOR` y ventana comparable, contar órdenes, sumar `TOTAL`, calcular mediana, número de entidades y familias, meses activos y proporción de Gran Compra. Revisar que variables correlacionadas, como volumen y monto, no dominen la distancia. Los estados son una foto al corte; excluirlos del primer perfil o analizarlos por separado con ventanas de maduración equivalentes.
- **Faltantes:** retrasos, conformidades, reseñas, facturación efectiva y calidad del servicio para preservar el objetivo original de desempeño. El CSV permite perfiles de actividad sin esos datos; no debe rellenarse lo faltante con proxies presentados como medidas reales.
- **Cambios futuros:** sustituir las métricas Olist de [`ml/train_sellers.py`](../ml/train_sellers.py); reutilizar `log1p`, escalado y K-Means, probar mínimo de actividad por ventana y reportar excluidos, tamaños y estabilidad temporal junto a Silhouette. Nombrar grupos a partir de sus centroides, sin términos como «proveedor problemático».

### 5. TextRank: resumen de órdenes y documentos de sustento

- **Objetivo:** producir un resumen extractivo en español de órdenes, condiciones o documentos de cambio de estado; presentar frases con su página y enlace de origen. No es un resumen de opiniones de compradores ni una verificación de cumplimiento.
- **Variables:** **448 009 URLs HTTPS** de órdenes generadas (ruta `obtenerPdfOrdenPublico`), **448 009 URLs HTTPS** a órdenes digitalizadas con extensión `.pdf` y **2 764** a documentos de sustento. Es cobertura de **enlaces**, no de PDFs legibles ni de contenidos distintos. El CSV tiene solo **4 descripciones de estado** distintas: **86 562 de las 86 574 no vacías** repiten «Actualizado automáticamente por la vinculación con el SIAF», siempre en `PAGADA`. No es un corpus.
- **Comprobación de acceso:** se eligió el primer enlace no vacío de cada tipo en cada año (12 enlaces, muestra no aleatoria). Los **12** devolvieron PDF tras codificar el espacio en la ruta cuando correspondía; **7** permitieron extraer texto y **5** no devolvieron texto con `pypdf`. Por tipo, hubo texto en **4/4** órdenes generadas, **2/4** digitalizadas y **1/4** sustentos. **199 343** URLs digitalizadas contienen espacios sin codificar; dos enlaces de la muestra fallaron en el cliente HTTP antes de esa normalización. Esto no estima la tasa de éxito del universo ni verifica la calidad del texto.
- **Faltantes:** un corpus de PDF o texto extraído, OCR para casos sin texto, trazabilidad por página y un conjunto revisado por analistas. Priorizar las órdenes generadas enlazadas por la fuente; para ampliar, usar documentación pública de PERÚ COMPRAS o expedientes autorizados de OECE/SEACE y de las entidades. Para el piloto documental no se necesita un portal distinto: la muestra ya confirma texto extraíble en las órdenes generadas.
- **Cambios futuros:** reutilizar el núcleo `TextRank + MMR` y la entrada de texto manual de [`summary_service.py`](../backend/app/services/summary_service.py), sin depender de notas ni temas de Olist. Descargar un piloto con límites y permisos, comprobar formato y texto, deduplicar versiones por documento, hacer OCR si procede, eliminar cabeceras repetidas, conservar páginas y revisar datos personales. Evaluar fidelidad de las citas y cobertura contra un resumen humano; TextRank no necesita entrenarse.

## 7. Fuga de información y evaluación

| Riesgo | Control propuesto |
|---|---|
| Predecir `TOTAL` con `SUB_TOTAL`, `IGV`, monto codificado en el documento o precio × cantidad de la cotización final | Excluir componentes del objetivo y documentos o precios no disponibles a la hora de estimar. Usar cantidades previas solo cuando exista un registro verificable y se necesite ese alcance. |
| Usar estados posteriores, fecha del último estado, presencia de sustento, descripción, URLs o identificadores como sustitutos del resultado | Excluirlos de los predictores prospectivos. `FECHA_PROCESO` y procedencia sirven para disponibilidad y auditoría, no para inferir la entrega o características de la orden. No confundir generación con publicación. |
| Medianas, codificación de categorías, selección de variables o imputación calculadas sobre el conjunto completo | Ajustar transformaciones en cada tramo de entrenamiento; construir estadísticas por fecha de disponibilidad, sin incluir la orden evaluada ni su futuro. Política explícita para entidades/categorías nuevas. |
| Backtest de SARIMAX que ve un mes antes de publicarse, usa ventana centrada o exógenas realizadas | Originar cada prueba con reportes ya disponibles, o simular cortes conservadores si faltan sellos de publicación y declararlo. No usar recuentos o montos futuros, ni rellenar con información posterior al origen. |
| Seleccionar solo órdenes efectivamente entregadas o pagadas y olvidar las abiertas | Definir ventana de maduración y censura; medir cobertura y sesgo de selección. Para ETA exigir recepción válida, no reinterpretar estados incompletos como tiempos de entrega. |
| Reutilizar versiones de la misma orden, ficha, foto o documento en entrenamiento y prueba | Controlar cardinalidad de uniones, agrupar fotos por ficha/SKU y deduplicar por hash y similitud. Reservar proveedores, entidades o familias nuevos como diagnóstico de generalización, aparte del corte temporal. |
| Usar segmentos descriptivos como predictores de un período incluido en su propia construcción | Ajustar escalado y clusters solo con datos previos al uso; al comparar ventanas, mantener definiciones, calcular estabilidad y distinguir cambios de composición de cambios de comportamiento. |

Para un experimento futuro, fijar **2025 como prueba retrospectiva final** antes de seleccionar hiperparámetros; desarrollar con cortes cronológicos en 2022–2024, documentar la fecha de disponibilidad de cada dato y reportar sensibilidad al cambio de régimen de 2024 y al cambio de codificación de categorías. Un resultado sobre reportes cerrados no acredita operación en tiempo real.

## 8. Problemática nacional y plan de implementación

**Propuesta: mejorar la planificación y trazabilidad del abastecimiento público recurrente en los Catálogos Electrónicos de Acuerdos Marco.** Equipos de logística y presupuesto necesitan estimar cuándo se concentrarán las formalizaciones, cuánto puede representar una orden comparable y qué tan concentrada está la oferta observada, sin revisar manualmente cada documento.

El piloto puede empezar con **útiles de oficina y limpieza** (169 783 órdenes en las dos familias), y añadir computadoras como prueba de montos altos. **SARIMAX** anticiparía carga operativa; **Gradient Boosting** daría un monto de referencia por orden; **K-Means** describiría la composición de proveedores; la **CNN** ayudaría a ubicar un bien en el catálogo a partir de su foto; **TextRank** permitiría revisar documentos vinculados. El eje común sería la **familia de catálogo versionada**, unida a la orden, las fichas y las fuentes documentales. No usar el sistema para adjudicar, vetar proveedores ni afirmar sobreprecio o incumplimiento de manera automática.

1. **Primero, vista analítica reproducible:** mantener inmutables los CSV, el consolidado y los artefactos actuales; tipar fechas y céntimos en una capa derivada, validar clave, monto y cobertura mensual, y versionar el maestro de categorías y los cortes.
2. **Después, prototipos independientes:** empezar con SARIMAX de volumen y K-Means de actividad. Probar HGB monetario cuando se documente qué se sabe antes de la cotización y en qué momento. Comparar contra líneas base y no conectar nada al frontend/backend hasta validar los resultados.
3. **En paralelo, fuentes complementarias:** ampliar la muestra de PDF por año, estado y tipo de enlace; solicitar fichas con imágenes y etiquetas; solicitar eventos de recepción y plazo solo si se mantiene el ETA. Medir tasa de enlace con orden/ítem, cobertura temporal, sesgo de faltantes y permisos antes de entrenar o publicar.
4. **Validación con usuarios:** contrastar con los [indicadores de Catálogos Electrónicos de PERÚ COMPRAS](https://www.gob.pe/institucion/perucompras/pages/10426-consultar-estadisticas-e-indicadores-de-los-catalogos-electronicos) usando el mismo universo; medir error frente a líneas base, estabilidad de perfiles, cobertura de imágenes y fidelidad documental. Revisar con analistas de logística y presupuesto antes de tomar decisiones a partir de las salidas.

## 9. Reproducción del hallazgo principal y referencias

Con Pandas, desde la raíz del repositorio, sin escribir en los datos:

```python
import pandas as pd

df = pd.read_csv(
    "commerceai_peru_consolidacion/salidas/ordenes_peru_compras_2022_2025_COMPLETO.csv",
    sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False,
)
raw = df["FECHA_FORMALIZACIÓN"]
origen = df["FUENTE_MES"]
aviso_original = raw.ne("") & raw.str[:7].ne(origen)
fecha = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S", errors="coerce")
pendientes = fecha.isna()
fecha.loc[pendientes] = pd.to_datetime(
    raw.loc[pendientes], format="%d/%m/%Y %H:%M", errors="coerce"
)
assert len(df) == df["ORDEN_ELECTRÓNICA"].nunique() == 448_009
assert origen.nunique() == 48 and int(aviso_original.sum()) == 7_880
assert origen.loc[aviso_original].value_counts().to_dict() == {"2024-06": 7_880}
assert fecha.notna().all() and fecha.dt.strftime("%Y-%m").eq(origen).all()
```

- Fuente primaria: [dataset de órdenes formalizadas](https://www.datosabiertos.gob.pe/dataset/%C3%B3rdenes-de-compra-realizadas-trav%C3%A9s-de-los-cat%C3%A1logos-electr%C3%B3nicos-central-de-compras), [metadatos de publicación](https://www.datosabiertos.gob.pe/api/3/action/package_show?id=30932ab9-2ee8-44d6-98c3-64628397ebc9), [diccionario oficial, p. 2](https://www.datosabiertos.gob.pe/sites/default/files/Diccionario_Datos_Bienes.pdf) y [ficha de junio de 2024](https://www.datosabiertos.gob.pe/dataset/%C3%B3rdenes-de-compra-realizadas-trav%C3%A9s-de-los-cat%C3%A1logos-electr%C3%B3nicos-central-de-compras-30). El portal declara licencia ODC-BY para el dataset; verificar por separado las condiciones de las imágenes y de otros documentos.
- Candidatos de complemento: [Catálogos Electrónicos de PERÚ COMPRAS](https://www.gob.pe/institucion/perucompras/pages/10239-acceder-a-la-plataforma-de-catalogos-electronicos), [Datos Abiertos del OECE](https://www.gob.pe/14272), [consulta de procedimientos SEACE](https://www.gob.pe/8192-buscar-procedimientos-de-seleccion-de-entidades-publicas) y [feriados históricos de Gob.pe](https://www.gob.pe/feriados/historicos). La cobertura y compatibilidad por `ORDEN_ELECTRÓNICA` de fuentes externas de recepción todavía no están demostradas.
- Punto de partida de los módulos actuales: [README de CommerceAI](../README.md) y [auditoría de los módulos vigentes](auditoria_final_modulos.md).

**Conclusión operativa:** directamente con el CSV, **SARIMAX de formalizaciones y K-Means de actividad**; también **Gradient Boosting de monto**, con un objetivo distinto del ETA y validación de disponibilidad previa. Necesitan datos peruanos adicionales **el ETA real** (recepción efectiva), **la CNN** (imágenes etiquetadas) y **TextRank** (contenido documental, inicialmente los PDF oficiales ya enlazados).
