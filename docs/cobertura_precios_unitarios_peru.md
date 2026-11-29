# M1 Perú: cobertura y calidad de precios unitarios en papelería

**Decisión: requiere más datos.** El piloto demuestra que se pueden extraer precios unitarios finales de PDF oficiales: **68 órdenes, 263 líneas conciliadas y 46 entidades compradoras**. Hay **20 líneas comparables retrospectivamente** de papel bond homologado blanco A4 de 75 g/m², por resma de 500 hojas. Hay **10 líneas adicionales** de A4 de 80 g/m² y **1** de A3 de 75 g/m², en estratos separados. Hay **0 registros verificados como aptos para entrenar**: no se obtuvo una versión de la ficha disponible al corte y asociada a cada consulta, ni una fecha verificable de disponibilidad histórica del precio por línea. Tampoco se acredita cobertura suficiente para generalizar entre fichas, períodos y entidades. No se entrenó, no se estimaron métricas predictivas y no se integró un pipeline.

El objetivo sigue siendo estimar **PEN sin IGV por unidad comercial de un bien definido antes de ver el precio final**. Se revisaron el [estudio de viabilidad individual](viabilidad_prediccion_individual_peru.md) y el [experimento de importe por orden](evaluacion_peru_montos.md). El nuevo objetivo no es `TOTAL` ni es otro pronóstico de conteos: M2 usa SARIMAX para pronosticar cuántas órdenes se formalizarán por período; M1 estima un precio para una línea individual.

## 1. Fuente y selección reproducible

- **Universo local:** CSV consolidado CEAM 2022–2025 de [PERÚ COMPRAS](https://www.datosabiertos.gob.pe/api/3/action/package_show?id=30932ab9-2ee8-44d6-98c3-64628397ebc9), SHA-256 `658d83a544b5f7871f490faa6afda9036b9dcc6d592866bcfb430707a90332ec`, comprobado contra el manifiesto. De las 448 009 órdenes del archivo, **122 879** coinciden con el rótulo normalizado `Útiles de escritorio, papeles y cartones` (mayúsculas, sin tildes ni prefijo separado de acuerdo). Esto cuenta órdenes del acuerdo, no líneas de papel. La muestra contiene dos rótulos de origen: 40 órdenes con `EXT-CE-2021-7` en el campo y 28 con el nombre solo; no se repuso el código ausente.
- **Cobertura (48):** para marzo, junio y septiembre de cada año, ordenar por SHA-256 de `m1-precios-v1:` concatenado con `ORDEN_ELECTRÓNICA` en UTF-8; tomar la primera orden para cada una de las primeras cuatro entidades distintas del estrato mensual.
- **Seguimiento (20):** usar las entidades de `OCAM-2022-300357-155-0` y `OCAM-2025-300687-31-0` como anclas. Para cada una, de marzo a agosto de su año, elegir hasta dos compras ordinarias de la familia, en el mismo orden de hash, omitiendo las ya seleccionadas. El tope total de ambos estratos era 72 documentos. La selección favorece comprobar repetición, no estimar prevalencia poblacional. La muestra de 68 contiene **66 órdenes no inspeccionadas** en el piloto de 22; los dos solapamientos no se suman como evidencia independiente.
- **Adquisición:** solo `ORDEN_ELECTRÓNICA_GENERADA` del CSV, por HTTPS en `apps1.perucompras.gob.pe`, ruta pública `OrdenCompra/obtenerPdfOrdenPublico`, sin credenciales, sin paralelismo y sin seguir redirecciones ajenas a la ruta oficial. Límite de 12 s por operación, 5 MiB y 15 páginas por documento, pausa de 450 ms entre solicitudes; parada ante 401, 403 o 429. **68/68 HTTP 200 y PDF legibles**, sin URLs ni hashes repetidos; máximo observado de 7 páginas. Capturas del 28/11/2026 en Perú (29/11 UTC). No se descargaron digitalizados ni sustentos.

**Acceso y reutilización no son lo mismo.** La ficha del dataset declara [ODC Attribution](https://opendefinition.org/licenses/odc-by/) para la base publicada. No se encontró una licencia específica para extraer masivamente o redistribuir anexos PDF generados y fichas del catálogo; `robots.txt` en el host de documentos devolvió 404, no una autorización. El piloto se limita a verificar accesibilidad pública y extraer campos para la auditoría local. No se redistribuyen PDF ni texto completo de fichas. Antes de ampliar, pedir a PERÚ COMPRAS un extracto oficial o confirmación escrita de condiciones, límites, atribución y tratamiento de datos personales. El [Estimador de precios](https://www.gob.pe/10247) es otro servicio: su manual indica acceso de operadores, no se intentó obtener históricos privados.

## 2. Extracción, integridad y trazabilidad

1. Verificar el hash del CSV y construir un manifiesto, incluidos fallos, con orden, URL exacta, mes de origen, formalización original, entidad, estrato, fecha UTC de captura, HTTP, tamaño, páginas y SHA-256 del PDF. La fecha de captura solo acredita que el documento era accesible **en ese momento**.
2. Validar cabecera `%PDF-` y leer texto nativo con PyMuPDF 1.28.2. Localizar `Precio Unitario`, separar columnas por coordenadas y renglones por `Nro`, manteniendo la página. Extraer el código impreso como cadena (admite alfanuméricos) y cuatro columnas numéricas. El encabezado inspeccionado indica precio unitario sin IGV e importe en PEN. No interpretar totales ni pies como productos; si cambia el formato, rechazar la orden o enviarla a revisión antes de intentar OCR.
3. Usar clave `orden + nro`, aritmética decimal y controles separados: numeración completa y única, cantidad y precio positivos, `cantidad × precio unitario + IGV de línea` vs. importe, suma de importes vs. `TOTAL` del CSV. Se validó el enlace a la capa existente por orden, la coincidencia de entidad y mes y la presencia de formalización normalizada. Los **263/263** renglones conciliaron sin diferencia, las **68/68** órdenes cuadraron con el CSV y no hubo alertas de plantilla en esta muestra. Conciliar dinero no valida que el texto o las unidades se hayan interpretado correctamente.
4. Separar **procedencia** (PDF, ordinal y tiempos), **especificación** (atributos y versión) y **resultado** (precio, cantidad final, IGV, importe, condiciones finales). Mantener estados distintos para «extraíble», «comparable retrospectivamente» y «disponible al corte». Una ficha sin fecha histórica no se convierte en una ficha disponible rellenando la fecha con formalización.

Ejemplos comprobables; las fechas se refieren a la **formalización** en el CSV, no a publicación:

| Orden oficial | Fecha | Página / línea | Producto y código impreso |
|---|---|---|---|
| [OCAM-2022-300357-125-0](https://apps1.perucompras.gob.pe//OrdenCompra/obtenerPdfOrdenPublico?ID_OrdenCompra=1562697&ImprimirCompleto=1) | 16/03/2022 | 2 / 1 | STANDFORD A4 75, `7750822191006` |
| [OCAM-2023-301794-34-0](https://apps1.perucompras.gob.pe//OrdenCompra/obtenerPdfOrdenPublico?ID_OrdenCompra=1947114&ImprimirCompleto=1) | 16/03/2023 | 2 / 1 | REPORT A4 80, `7891191003757`; no unir al REPORT A4 75 |
| [OCAM-2024-301817-7-0](https://apps1.perucompras.gob.pe//OrdenCompra/obtenerPdfOrdenPublico?ID_OrdenCompra=2700997&ImprimirCompleto=1) | 15/03/2024 | 2 / 1 | XEROX A4 75, `103R01201` |
| [OCAM-2025-300687-31-0](https://apps1.perucompras.gob.pe//OrdenCompra/obtenerPdfOrdenPublico?ID_OrdenCompra=3161981&ImprimirCompleto=1) | 31/03/2025 | 2 / 1 | REPORT A4 75, `7891191003733` |

Artefactos **locales, ignorados por Git**, en `data/peru_compras/m1_piloto_precios_v1/`: `documentos.json` (manifiesto, SHA-256 `c85f1a1a654ce13fd8cd45afd36b259c57f2210cb3912f5650eceb9afc3991bd`), `lineas_piloto.jsonl` (extracción intermedia, no redistribuir) y `papel_a4_75_resma500_solo_diagnostico.csv` (cohorte de 20, no apta para entrenamiento). En esa misma carpeta se conservan `peru_precios_piloto.py` y `peru_precios_cobertura.py`, diagnósticos locales, no un pipeline integrado a M1. Si se autoriza repetir la captura, ejecutar desde la raíz, con Python 3.12, PyMuPDF 1.28.2 y pandas 3.0.3; fijar `M1_PRECIOS_PILOTO_DIR` a una **carpeta nueva** bajo `data/peru_compras/`, ejecutar primero el script de muestreo y luego el de cobertura (con `PYTHONPATH` apuntando a la raíz). Los PDF y sus hashes pueden cambiar si el servidor los regenera, aunque la selección de órdenes sea la misma.

## 3. Cobertura y comparabilidad

| Año del archivo de origen | Órdenes | Entidades | Líneas conciliadas | Papel bond de cualquier tipo | A4 blanco homologado 75 g/m², resma de 500 |
|---|---:|---:|---:|---:|---:|
| 2022 | 24 | 12 | 90 | 16 | 7 |
| 2023 | 12 | 12 | 36 | 4 | 1 |
| 2024 | 12 | 11 | 55 | 6 | 3 |
| 2025 | 20 | 13 | 82 | 14 | 9 |
| **Total** | **68** | **46 distintas** | **263** | **40** | **20** |

- **Identificación:** 259 líneas con código extraído y 228 códigos literales distintos. Código de producto impreso ≠ ID interno de ficha ni prueba de que sea un GTIN. Para la cohorte de A4 75 se reconoce la especificación, pero se mantienen grupos separados por código, marca literal y unidad. Para entrenar se necesitaría cruzarlos con una ficha de catálogo versionada. No imputar unidad por precio ni convertir resma, paquete y caja como sinónimos.
- **Papel (40 líneas):** 20 A4 blanco homologado de 75 g/m², 10 A4 blanco homologado de 80 g/m² y 1 A3 blanco homologado de 75 g/m², todos por resma de 500 con código identificado. Otras 2 líneas A4 de 80 rotulan resma, pero presentan campos intercalados en el texto posicional y quedaron fuera de las cohortes estrictas. Las 7 restantes son papel no homologado rotulado como paquete, con colores y gramajes distintos; no se agregaron a las resmas. Que el extractor estricto encontrara 33 unidades rotuladas `RESMA` no significa que las otras 230 líneas carezcan todas de unidad en el PDF.
- **Ampliación de producto:** el cribado textual detectó 30 bolígrafos, 24 plumones, 10 pegamentos y 8 perforadores. La revisión de ejemplos encontró `UNIDAD` en texto libre: para comparar hacen falta, respectivamente, tipo de tinta/punta/color, tipo de plumón/ancho/color, composición y contenido en mL, y espigas/capacidad. Esas categorías son recuentos descriptivos, no cohortes entrenables. Primero validar unidades por producto y fichas vigentes; no incorporar el texto libre completo.

| Código impreso / marca literal | Especificación y unidad | Líneas | Meses de origen distintos | Entidades |
|---|---|---:|---:|---:|
| `7891191003733` REPORT | A4 75, resma × 500 | 5 | 4 | 1 |
| `7750822191006` STANDFORD | A4 75, resma × 500 | 4 | 4 | 1 |
| `103R01201` XEROX | A4 75, resma × 500 | 3 | 3 | 3 |
| `PB1CCP750004` KERO | A4 75, resma × 500 | 2 | 2 | 2 |
| `3013018752592` MILLENIUM | A4 75, resma × 500 | 2 | 2 | 2 |
| `7750822010437` ATLAS | A4 75, resma × 500 | 1 | 1 | 1 |
| `7750822010420` ATLAS | A4 75, resma × 500 | 1 | 1 | 1 |
| `7891173022868` CHAMEX | A4 75, resma × 500 | 1 | 1 | 1 |
| `PB1CCP750004` KERO COPY | A4 75, resma × 500 | 1 | 1 | 1 |

La cohorte estricta cubre **8 códigos y 9 grupos conservadores** (KERO y KERO COPY no se unen sin confirmar el alias), **20 órdenes, 15 meses de origen y 11 entidades**. Dos entidades aportaron **11/20** líneas (6 y 5); las otras 9 aportaron una cada una. Además, **11/20** líneas provienen del seguimiento y solo 9 del estrato de cobertura.

En A4 de **80 g/m²**, siempre como cohorte separada, se observaron ATLAS `7750138852660` (3), GALLO COPY `PB1CCP750038` (3), REPORT `7891191003757` (2), ARTWORK `PB1CBS750007` (1) y CHAMEX `7891173023315` (1). El único A3 de **75 g/m²** fue GALLO `PB1CBB750009`. La igualdad de gramaje, dimensiones y empaque no autoriza a tratar distintas marcas como una misma ficha ni a ignorar condiciones comerciales que no se verificaron (p. ej., flete o plazo).

### Antecedentes: repetición no equivale a información disponible

Para A4 75 se contó, por línea, lo que quedaba de su **mismo código y marca literal** en órdenes distintas formalizadas antes. Luego se ensayó una sensibilidad: exigir que el máximo `FECHA_PROCESO` de su lote mensual más 30 días fuese anterior a la formalización de la línea evaluada. **Ambos son diagnósticos retrospectivos**, no cortes de compra ni evidencia de publicación. La formalización es posterior al momento en que se querría predecir; el margen de 30 días tampoco garantiza disponibilidad.

| Cobertura medida en el piloto A4 75 | Solo orden cronológico por formalización | Sensibilidad por lote + 30 días | Disponibilidad real al corte previo |
|---|---:|---:|---:|
| Líneas con al menos un antecedente del grupo | 11/20 | 6/20 | 0/20 verificadas |
| Grupos con algún caso con antecedente | 5/9 | 4/9 | 0/9 verificados |
| Grupos con algún caso con antecedentes en dos o más meses | — | 2/9 | 0/9 verificados |

Incluso con el filtro simulado, **14/20** líneas no tienen antecedentes aprovechables y solo dos grupos muestran antecedentes de más de un mes al evaluar al menos un caso. No se puede afirmar que ninguna ficha tenga historial suficiente en términos operativos, ni extrapolar los porcentajes al canal. La cohorte principal comparte gramaje, formato y presentación; con estos datos, aprender por marca o entidad corre el riesgo de memorizar series cortas en vez de aprender relaciones de precio.

## 4. Evidencia anterior al resultado y variables candidatas

El [formato oficial de consolidación de necesidades de papel bond, compra N.° 2](https://www.gob.pe/institucion/perucompras/informes-publicaciones/4906897-consolidacion-de-necesidades-de-papel-bond-homologado-para-la-compra-n-2), publicado el **30/11/2023**, enlaza un [XLSX oficial](https://cdn.www.gob.pe/uploads/document/file/5506959/4906897-formato-1-papel-bond.xlsx) que se verificó legible. En la hoja `Papel Bond`, filas 18–19, están diferenciados A4 de **75 y 80 g/m²**, blanco, dimensiones, espesor y resma de **500**; se pide cantidad por mes de entrega de 2024. Es un formato **sin cantidades llenadas ni órdenes enlazadas**. Prueba que esas especificaciones genéricas se publicaron para planificar esa compra, no que un código o marca concreta estuviera disponible antes para las órdenes del piloto. No permite retrotraer la prueba a 2022. El [buscador oficial de fichas](https://buscadorcatalogos.perucompras.gob.pe/) muestra el acuerdo vigente; dos búsquedas por códigos del piloto no aportaron una ficha histórica con fecha y versión verificables.

| Campo | Uso en M1 |
|---|---|
| Categoría, dimensiones, gramaje, color, presentación y norma aplicable | Candidatos si salen de la ficha o especificación **vigente y observable en la consulta**. Ayudan solo si hay variación compatible entre cohortes y soporte histórico. Nunca inferirlos de la oferta final y atribuirlos al pasado. |
| Mediana/último precio comparable, antigüedad, dispersión, número de órdenes y meses previos | Candidatos con sentido para Gradient Boosting, calculados por fecha real de disponibilidad. Código y unidad son llaves para reunir antecedentes, no números ordinales para el modelo. Evitar que variables de soporte sean un sustituto de la identidad de un comprador. |
| Cantidad solicitada, región y plazo de despacho solicitado | Candidatos opcionales si constan en requerimiento previo fechado y unido a la consulta. Evaluar señal incremental con y sin estos campos. No reemplazar por cantidad, destino o plazo de la orden final. |
| Número de orden, URL, RUC, código en bruto, proveedor adjudicado | Orden/URL/RUC/código para trazabilidad, joins, exposición y evaluación por grupos, no como predictores directos; excluir proveedor adjudicado. |
| Precio unitario, importe, IGV, subtotal y cantidad finales; formalización o estado posteriores | Precio unitario final **solo etiqueta**. Los demás, solo controles o evidencia documental; no entradas. No usar plazos pactados como observación de entrega ni `FECHA_PROCESO` como fecha de publicación. |

## 5. Validación propuesta y condición para avanzar

1. **Obtener datos autorizados con historia:** pedir a PERÚ COMPRAS un extracto de líneas con precio unitario sin IGV, diccionario de unidades y flete, identificador de ficha y sus versiones, y una fecha auditable de publicación/disponibilidad por línea. Para el caso de uso por requerimiento, sumar consultas o solicitudes previas con ID, fecha y enlace a la línea final. En un piloto alternativo, se puede registrar prospectivamente qué fichas se eligieron, cuándo se conocían y cuándo aparecieron precios; no reconstruir retrospectivamente consultas que no existieron.
2. **Revisar soporte, no imponer un umbral de filas:** una vez obtenido el extracto, medir ausencia de etiquetas y versiones, concordancia de unidades, concentración por entidad, exposición de cada ficha a distintos meses y compradores, y estabilidad de las medianas en distintas ventanas. Evaluar qué proporción de consultas tendría precio de referencia antes del corte. El conjunto solo de A4 75 es demasiado homogéneo en atributos físicos para justificar por sí solo el aprendizaje entre productos. Ampliar primero a 80 y después a otras fichas con atributos verificados, con métricas separadas por unidad y cohorte.
3. **Partición cronológica por fecha de consulta previa:** ventanas de desarrollo 2022–2024 y 2025 solo como diagnóstico si se recupera disponibilidad real; 2025 ya fue inspeccionado. Reservar un bloque posterior intacto (2026 si se verifica cobertura/adquisición temporal sin mirar etiquetas, o captura prospectiva). Mantener todas las líneas de una orden o requerimiento y las revisiones juntas; en cada corte usar solo antecedentes publicados **estrictamente antes** y excluir la orden/requerimiento evaluados. Informar por separado fichas nuevas, entidades no vistas y casos sin soporte.
4. **Baselines antes del regresor:** último precio comparable, mediana histórica y mediana de ventana reciente por ficha versionada y unidad. Sin respaldo, abstenerse; una reserva por familia solo si se demuestra equivalencia, con su cobertura separada. Comparar luego un `HistGradientBoostingRegressor` de pérdida absoluta en exactamente los mismos casos, con MAE y MedAE en PEN por unidad, sesgo, errores de cola y cobertura por ficha/entidad/período. Si no aporta mejora estable frente a la mediana, no integrar el regresor.

El siguiente paso no es descargar el archivo completo ni entrenar. Es **obtener un extracto autorizado, fechado y enlazable**. El piloto de PDF es reproducible para verificar extracción y comparabilidad inicial, pero no sustituye ese extracto. Se conservaron los datos de origen, el experimento anterior y el resto de CommerceAI sin cambios.
