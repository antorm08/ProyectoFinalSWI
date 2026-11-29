# M5 · Resumen de documentos comerciales

M5 ayuda a comerciantes y asesores a leer textos en español y boletines peruanos. Selecciona oraciones originales, sin generar afirmaciones ni recomendaciones. Funciona sin servicios externos de IA y sin entrenamiento. No sustituye la lectura de la fuente ni es un servicio de OCR, de carga de PDF o de extracción arbitraria por URL.

## Fuentes verificadas y alcance

| ID | Publicación / período de datos | Secciones disponibles (páginas físicas del PDF) |
|---|---|---|
| `inei-servicios-2026-09` | [INEI, Sector Servicios N.º 9](https://www.gob.pe/institucion/inei/informes-publicaciones/8624700-boletin-del-sector-servicios-n-9-setiembre-2026), 18/09/2026; **julio de 2026** | `panorama`: 1 y 3 (269 palabras, 8 oraciones elegibles); `ramas`: 2 (516, 18) |
| `produce-boletin-2026-01` | [PRODUCE, Comercio Interno](https://www.producempresarial.pe/enero-2026-boletin-estadistico-de-comercio-interno-2/), 08/04/2026; **enero de 2026**, con comparaciones 2021–2025 en factoring | `coyuntura`: 4 y 5 (161, 6); `factoring`: 17 y 18 (509, 12). Folios impresos 3, 4, 16 y 17 respectivamente. |

El [manifiesto de fuentes](sources.json) fija el enlace directo oficial, tamaño, SHA-256, términos y fecha de descarga. Ambos originales son de acceso público, sin licencia de redistribución integral confirmada. Se citan y enlazan; **no se versionan ni se distribuyen PDFs, corpus ni derivados extensos**. Mantenerlos localmente, preferiblemente en un volumen de solo lectura para la API. El límite de citas por solicitud reduce el tamaño de la respuesta, pero no concede derechos de redistribución ni impide recuperar extractos con múltiples consultas. No publicar el corpus en un servicio abierto sin revisar derechos.

## Preparación y arquitectura

`ml/smartretail/document_corpus.py` comprueba firma, tamaño y SHA-256 de ambos originales; verifica de nuevo el hash de los bytes que entrega a PyMuPDF. La [curación](document_curations.json) identifica los bloques de texto por página, fija explícitamente el orden de lectura (también cuando una oración de PRODUCE cruza columnas dentro de la misma página) y exige anclas iniciales. Se inspeccionaron las siete páginas en render; se excluyeron encabezados, pies, gráficos, créditos, tablas y sus notas por lista de bloques autorizados y guardas contra etiquetas de notas, caracteres de sustitución o fragmentos incompletos. No se intenta recomponer tablas. Si el bloque falta o su capa de texto no es utilizable, falla la preparación, sin OCR.

La limpieza unifica espacios en NFC y reagrupa saltos de renglón, reteniendo el guion léxico; contrasta tokens numéricos antes y después. Los separadores numéricos originales no se corrigen ni se reformatean. El segmentador protege abreviaturas españolas frecuentes (`Sra.`, `art.`, `p. ej.`), trata los saltos dobles como separadores y exige cuatro palabras y doce letras por oración elegible. No implementa un analizador completo de abreviaturas o texto sin puntuación. En resultados se preserva el orden de lectura; las citas tienen ordinal en el ámbito elegido, página física y, cuando existe, folio impreso. La opción «Toda la narración curada» no representa el PDF completo.

El exportador produce `manifest.json`, `corpus.json` y `evaluacion.json` en un directorio **nuevo**. El corpus almacena texto curado separado por página, metadatos, configuración de evaluación mediante huella y métricas agregadas. El backend solo abre JSON locales y valida SHA-256, versión, identificador, cobertura y conteos de las secciones. El manifiesto es una raíz de confianza local, no una firma. FastAPI nunca abre ni descarga un PDF. Sin corpus, el texto libre sigue funcionando.

## Experimento reproducible

[Protocolo v1](document_protocol.json), definido antes de comparar: cuatro secciones, presupuestos iguales de **2 y 3 oraciones**, ocho casos por método. Son los mismos boletines ya inspeccionados en viabilidad; las secciones no son muestras independientes. Los tres algoritmos descartaron duplicados literales conservando la primera aparición:

- **Lead-k:** primeras `k` oraciones elegibles, sin ranking. Aprovecha la estructura de boletines que adelantan sus hallazgos; puede perder ideas posteriores.
- **TextRank clásico:** reutiliza la vectorización de caracteres `char_wb` de 3 a 5 caracteres del servicio de reseñas, con TF-IDF sublineal. El coseno es similaridad léxica robusta a variantes de palabras, no una medida de significado. PageRank uniforme, amortiguación `0,85`, sin lazos. Si se exceden 400 candidatas, conserva las más próximas al centroide antes del grafo.
- **TextRank + MMR:** mismo grafo y puntuación, con `λ=0,7` y exclusión de coseno `>0,6` cuando existe otra candidata. Penaliza la redundancia sin sustituir el texto. No se usan estrellas, temas Olist ni el segmentador histórico portugués.

La compresión es **palabras del resumen / palabras de entrada analizada** (no `1 − ratio`). Se contabilizan todas las palabras de entrada incluso fuera de las oraciones elegibles; los números con separadores se cuentan como un token. El proxy de redundancia es el coseno medio entre pares elegidos, con el mismo TF-IDF de caracteres para todos los métodos. Fidelidad literal y numérica y trazabilidad verifican las oraciones emitidas contra la capa curada y sus anclas; **no verifican que una cifra publicada sea correcta ni que un extracto aislado conserve suficiente contexto**. El orden se comprueba mediante los ordinales; no mide coherencia semántica. Mediana de 5 ejecuciones tras calentamiento por caso, luego mediana entre casos, CPU con un hilo; mide la selección, no extracción PDF, HTTP o render.

| Método | Casos | Compresión media | Coseno medio | Mediana (ms) | Literal / cifras y fechas / ancla / orden |
|---|---:|---:|---:|---:|---|
| **Lead-k** | 8 | 28,98 % | **0,1745** | 0,002 | 100 % / 100 % / 100 % / 100 % |
| TextRank | 8 | 27,55 % | 0,2835 | 8,530 | 100 % / 100 % / 100 % / 100 % |
| TextRank + MMR | 8 | 25,92 % | 0,2417 | 10,294 | 100 % / 100 % / 100 % / 100 % |

**Predeterminado provisional: TextRank + MMR**, por combinar ranking y penalización de redundancia, no por superioridad semántica demostrada. Lead-k fue el ganador del criterio léxico del protocolo y sigue disponible como baseline. Ambos modos permiten elegir también TextRank. No se recalculó ni alteró la tabla; el corpus anterior sigue siendo compatible (`tecnica` en el artefacto registra el ganador diagnóstico, no la política de servicio). La decisión definitiva depende de la evaluación humana; no hay ROUGE ni cobertura/coherencia validadas. El límite oficial es 5 oraciones y hasta la mitad de las elegibles únicas (mínimo 1).

### Referencias humanas pendientes

El protocolo contiene el conjunto diagnóstico para ensayo de la rúbrica. Para validar: añadir al menos dos ediciones nuevas por institución, no usadas para curar reglas, y textos libres en español entregados con permiso. Particionar por **documento/edición** (no por página). Antes de ver salidas, dos revisores anotan por separado ideas indispensables y relevantes, con página, cifra, unidad, período y comparador, y concilian desacuerdos. Presentar los métodos anonimizados y con presupuesto común. Registrar:

| Aspecto | Rúbrica |
|---|---|
| Cobertura | Para cada idea de referencia: 0 ausente, 1 parcial, 2 completa. Dividir por el máximo posible por documento. |
| Fidelidad y trazabilidad | Por afirmación: correcta, pierde contexto o contradice; verificar texto, página y fecha/unidad/comparador en el PDF. Marcar errores críticos por separado. |
| Redundancia humana | 0 grave (repite gran parte), 1 parcial, 2 sin repeticiones materiales. |
| Coherencia | 0 incomprensible, 1 comprensible con saltos, 2 fluye sin depender de antecedentes omitidos. |

Guardar juicios iniciales, acuerdo entre revisores y versión conciliada. Un error crítico de cifra, período, unidad o página impide declarar validada la edición. No usar salidas automáticas como referencia; ROUGE solo si hay resúmenes humanos comparables y consensuados. La [hoja de casos](document_human_cases.csv) no contiene calificaciones.

## API, pantalla y ejemplos

Base: `/api/smartretail/v1/documentos`.

| Método y ruta | Contrato |
|---|---|
| `GET` base | Catálogo con disponibilidad, motivo, edición, metadatos y secciones; `200` con `disponible: false` si falta el corpus o es incompatible. |
| `GET /{documento_id}` | Metadatos y secciones del documento, sin texto curado completo. |
| `GET /tecnica` | Técnica activa, configuración, métricas verificadas si hay corpus y estado de evaluación humana. |
| `POST /resumir` | `texto` (20–200.000 caracteres) **o** `documento_id` y `seccion_id` opcional. `n_oraciones` entero 1–15, por defecto 3; `tecnica` opcional (`lead_k`, `textrank`, `textrank_mmr`, esta última por defecto). Devuelve resumen, recuentos, ratio, técnica, citas y avisos; metadatos solo en modalidad oficial. |

`422` para entrada inválida o sin oración elegible, `404` para documento/sección desconocidos con corpus instalado y `503` para modalidad oficial sin corpus válido. El texto libre no atribuye páginas ni metadatos externos.

**Ejemplo oficial:** `{"documento_id":"produce-boletin-2026-01","seccion_id":"coyuntura","n_oraciones":1,"tecnica":"lead_k"}` devuelve «En enero de 2026, las ventas del sector comercio interno se incrementaron en 9.5% interanual.» (PDF p. 4, folio 3; **15/161 palabras, 9,32 %**).

**Ejemplo libre:** con Lead-k, al pegar esa oración seguida de «En enero de 2026, el PBI nacional creció en 3.5% interanual, respecto al mismo mes del año 2025.» y pedir una oración, devuelve la primera (**15/34 palabras, 44,12 %**), con página y documento nulos. El modo libre no pretende verificar su procedencia.

La pantalla `/smartretail/documentos` está en el menú de SmartRetail y deja intacta la ruta `/smartretail/mercado`. Muestra el resumen, citas clicables al PDF, estadísticas, técnica y métricas. No recopila anotaciones ni envía texto a un proveedor externo.

## Instalación y verificación

Desde la raíz (PowerShell, Python 3.12). Instalar las dependencias offline en un entorno con las dependencias de backend existentes; PyMuPDF solo es necesario al preparar el corpus, bajo sus términos AGPL o comerciales. No se incorpora al servidor ni a una imagen de la aplicación:

```powershell
# En una carpeta externa, guardar los PDF oficiales como inei2026.pdf y produce.pdf.
$fuentes = 'C:\ruta\a\originales'
$python = '.\backend\.venv\Scripts\python.exe'
& $python -m pip install -r ml/smartretail/requirements-documents.txt
& $python -B -m ml.smartretail.verify_sources --root $fuentes --module M5
$env:PYTHONPATH = 'backend'
& $python -B -m ml.smartretail.document_corpus --root $fuentes --output data/smartretail/documentos-v1
& $python -m uvicorn app.main:app --app-dir backend --port 8000
# En otra terminal:
npm.cmd --prefix frontend run dev
```

Usar otro directorio de salida si ya existe `documentos-v1`; `SMARTRETAIL_CORPUS_DIR` permite apuntar a él. `evaluacion.json` registra versiones, curación, casos por sección y método, y tiempos; el hash del corpus puede variar entre corridas por las latencias medidas. `GET /api/smartretail/v1/documentos` comprueba disponibilidad. Para pruebas con los PDF reales: `$env:SMARTRETAIL_DOCUMENT_SOURCE_ROOT = $fuentes`, y `& $python -B -m unittest ml.tests.test_smartretail_documents -v`. Con ambos servicios y corpus preparados, ejecutar `npm.cmd --prefix frontend run test:e2e -- smartretail-documents`.

SHA-256 de la corrida de referencia: `corpus.json` = `9e50b957f3d31b694f749a63392779378a63f5cd7073450e46e3e2244b70ce51`; `evaluacion.json` = `f3dda7129ed97a573eb0ae20ec08b07e925901cf87060c507ec371c24f8d5b30`.

### Evidencia de pruebas

- Dos fuentes verificadas por SHA-256; control con copia alterada, PDF sin capa de texto y notas de tablas. Se inspeccionaron todos los folios curados en render y se comprobó que las citas nunca asignan folio si la página no lo imprime.
- Python: **207 aprobadas**, incluidas 10 nuevas de M5 y la regresión de M2 y CommerceAI. La corrida final usó scikit-learn 1.9.1 del entorno de backend: adelantar el directorio de paquetes del usuario en `PYTHONPATH` cargaba 1.9.0 e invalidaba artefactos históricos. No se cambiaron esas dependencias ni artefactos.
- Playwright: **45 aprobadas**, 33 en escritorio (29 históricas, 2 de M2 y 2 de M5) y 12 repitiendo ambos módulos en móvil, tableta y escritorio compacto. Prueba de texto libre cuando el catálogo no está disponible, ambos documentos reales, citas a páginas y accesibilidad axe. Los resúmenes de ambos flujos se calcularon en la API real.
- TypeScript/Vite: instalación local compilada; aviso conocido por tamaño del chunk histórico principal.
- `ml/tests/test_products.py` no se ejecutó por la incompatibilidad previa de Torch/torchvision. La inferencia de imágenes histórica sí se probó en Playwright. Docker Compose no se probó (Docker no está disponible en el equipo).
