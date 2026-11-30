# M3 · Catalogación visual de productos frescos

**Finalidad:** ayudar a una persona que atiende o cataloga productos en un pequeño comercio a sugerir una categoría a partir de la foto de un producto. La sugerencia es revisable y no se guarda. El módulo no identifica SKU, marcas, variedades, maduración, calidad, precio, peso ni seguridad alimentaria. **No se ha validado la generalización a comercios peruanos.**

## Entorno CPU y modelo histórico

Antes de M3, el entorno de backend tenía Python **3.12.10** y Torch **2.15.0+cpu**, sin torchvision. El Python del usuario sí tenía Torch **2.5.1+cu121** y torchvision **0.20.1**: mezclar los paquetes no constituía una pareja CPU reproducible. Se usó la [pareja oficial de PyTorch](https://pytorch.org/get-started/previous-versions/) **Torch 2.14.1+cpu / torchvision 0.29.1+cpu** de los wheels CPython 3.12 `win_amd64`, aislada para entrenamiento y pruebas. En ella se verificó importación, `torchvision.ops.nms`, salida de MobileNet y carga de TorchScript histórico con diez salidas. **Las 24 pruebas de `test_products.py` pasaron**, incluida la prueba de entrenamiento rápido con Fashion-MNIST local; no se sustituyó ni actualizó el artefacto histórico.

El servidor no importa torchvision para inferencia. Se conserva compatibilidad con el Torch **2.15.0+cpu** ya operativo y se recomienda el pin de entrenamiento para instalaciones reproducibles. TorchScript se usa por compatibilidad con CommerceAI y porque se verificó la paridad; PyTorch ya marca la API JIT como deprecada, lo que queda como riesgo de mantenimiento. No se actualizaron las demás dependencias ni se requirió GPU/Colab.

## Fuente y taxonomía

[Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset/tree/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc), Klasson, Zhang y Kjellström, [WACV 2019](https://arxiv.org/abs/1901.00711). Se verificaron el ZIP original, revisión exacta `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc`, comentario ZIP, CRC y SHA-256 del [manifiesto](sources.json). La licencia MIT está presente en el repositorio; se excluyeron fotografías icónicas y descripciones de terceros. No se redistribuyen fotos ni pesos en Git.

Se contrastaron `classes.csv` y los tres manifiestos oficiales con todos sus miembros. **5.421 JPEG RGB legibles** (2.640/296/2.485), resoluciones 348×348, 348×464 y 464×348. No había duplicados de archivo ni de píxeles RGB orientados; en el subconjunto elegido tampoco se encontraron candidatos dHash entre particiones (Hamming ≤4). Es una auditoría heurística: no garantiza ausencia de casi duplicados fuera de ese radio ni independencia por tienda/sesión. Los manifiestos no certifican esa agrupación.

| ID grueso · etiqueta original | Etiqueta M3 | Train | Val | Test oficial revisitado |
|---|---|---:|---:|---:|
| 0 · Apple | Manzana | 278 | 22 | 276 |
| 7 · Melon | Melón | 108 | 15 | 107 |
| 9 · Orange | Naranja | 57 | 5 | 56 |
| 13 · Pear | Pera | 116 | 5 | 108 |
| 18 · Satsumas | Mandarina tipo satsuma | 70 | 5 | 68 |
| 38 · Pepper | Pimiento morrón | 112 | 15 | 110 |
| 39 · Potato | Papa | 46 | 5 | 43 |
| 41 · Tomato | Tomate | 127 | 8 | 100 |
| **Total** | | **914** | **80** | **868** |

`Melon` incluye originalmente sandía (`Watermelon`, ID fino 14), y `Potato` incluye camote (`Sweet-Potato`, 75); ambos se excluyeron por semántica **antes de entrenar**. Pimiento abarca solo morrones y satsuma no equivale a toda mandarina. Las ocho clases pasan los mínimos predefinidos de 30 imágenes en train y 5 en val, pero cinco en val dan evidencia débil por clase.

## Preparación, comparación y selección

Se compartió el [preprocesador](../../backend/app/services/smartretail/fresh_input.py) entre entrenamiento, evaluación e inferencia. Comprueba formato real y decodificación, aplica orientación EXIF, compone transparencia sobre gris 128, convierte a RGB, mantiene proporción con relleno y resize bilineal a **160×160**, y usa media/desviación RGB ImageNet. Solo train añade una vista con espejo horizontal; la validación y el test son deterministas.

El [protocolo](vision_protocol.json) fija las particiones, semillas 2026/17/71, hiperparámetros y criterios. La clase mayoritaria se fija en train. La logística se ajusta sobre histogramas RGB de ocho bins, medias y desviaciones globales y de cuatro cuadrantes, con escalado aprendido en train y ponderación de clases. MobileNetV2 usa pesos oficiales [`IMAGENET1K_V2`](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth), comprobados por hash antes de cargar `state_dict` con `weights_only=True`; los pesos se mantienen locales. Se conserva la normalización ImageNet, no el tamaño/crop de la receta original. Se entrena una cabeza lineal con el backbone fijo y se compara con una afinación de los **dos últimos bloques de features y la cabeza** (BatchNorm en modo evaluación). El prefijo congelado se calcula por lotes y se reutiliza en CPU.

Se exige F1 macro ≥0,70, recall de cada clase ≥0,40 y mejora ≥0,04 sobre logística en validación. Se prefiere la cabeza congelada si la ventaja de afinar es menor a 0,015. El ajuste parcial fue elegido en **val**; ni clases, ni pesos ni arquitectura se seleccionaron con test. Las dos semillas adicionales comprobaron estabilidad, no seleccionaron el mejor intento. La prueba oficial ya fue consultada en viabilidad: se reporta como **prueba retrospectiva/revisitada**, no como evaluación independiente.

| Método | Accuracy val | Balanceada val | Precisión macro val | F1 macro val | Accuracy test | Balanceada test | Precisión macro test | F1 macro test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mayoría | 0,2750 | 0,1250 | 0,0344 | 0,0539 | 0,3180 | 0,1250 | 0,0397 | 0,0603 |
| Logística RGB | 0,4000 | 0,3527 | 0,3531 | 0,3375 | 0,4954 | 0,4661 | 0,4609 | 0,4543 |
| MobileNetV2 congelada | 0,9250 | 0,9220 | 0,8966 | 0,8928 | 0,8664 | 0,8399 | 0,8446 | 0,8392 |
| **MobileNetV2 parcial** | **0,9625** | **0,9417** | **0,9435** | **0,9322** | **0,8790** | **0,8468** | **0,8570** | **0,8485** |

Recall macro coincide con exactitud balanceada en esta clasificación multiclase. En validación, el F1 macro por semilla del ajuste parcial fue **0,9322 / 0,9196 / 0,9237**, y con cabeza congelada **0,8928 / 0,8879 / 0,8768**. En test la ventaja es menor que en validación, pero no se reordenan candidatos.

### Resultados del seleccionado, prueba revisitada

| Clase | Precisión | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| Manzana | 0,900 | 0,946 | 0,922 | 276 |
| Melón | 0,970 | 0,916 | 0,942 | 107 |
| Naranja | 0,554 | 0,732 | 0,631 | 56 |
| Pera | 0,827 | 0,750 | 0,786 | 108 |
| Satsuma | 0,731 | 0,559 | 0,633 | 68 |
| Pimiento morrón | 0,964 | 0,982 | 0,973 | 110 |
| Papa | 0,930 | 0,930 | 0,930 | 43 |
| Tomate | 0,980 | 0,960 | 0,970 | 100 |

Matriz de confusión: filas reales, columnas predichas, antes de aplicar la revisión.

| Real ↓ / Predicha → | Manzana | Melón | Naranja | Pera | Satsuma | Pimiento | Papa | Tomate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Manzana | 261 | 0 | 1 | 10 | 2 | 0 | 0 | 2 |
| Melón | 2 | 98 | 1 | 3 | 0 | 1 | 2 | 0 |
| Naranja | 1 | 3 | 41 | 1 | 10 | 0 | 0 | 0 |
| Pera | 22 | 0 | 2 | 81 | 0 | 3 | 0 | 0 |
| Satsuma | 0 | 0 | 29 | 0 | 38 | 0 | 1 | 0 |
| Pimiento | 0 | 0 | 0 | 0 | 2 | 108 | 0 | 0 |
| Papa | 0 | 0 | 0 | 3 | 0 | 0 | 40 | 0 |
| Tomate | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 96 |

Los errores cítricos son asimétricos: **29 satsumas → naranja y 10 naranjas → satsuma**. Un máximo softmax no distingue de forma fiable categorías no incluidas. No usar a ciegas la sugerencia para separar cítricos.

### Revisión y abstención

La regla maximiza cobertura entre los cortes observados **solo en validación**, con ≥90 % de exactitud entre sugerencias y ≥40 % de cobertura. Si no hay corte elegible, exige revisión para todas las fotos. El primer pase tenía además el centinela numérico cero; como alcanzaba la misma cobertura que el menor máximo observado en validación, se retiró ese centinela para que el corte operativo refleje un valor realmente observado. La reevaluación volvió a elegir desde validación antes de puntuar test; no cambió las clases, arquitectura, pesos ni usó el test para decidir el corte. Los valores sobre test son diagnósticos y no objetivos de la regla.

**Corte operativo: 0,40003076.** Debajo del corte se devuelve `revisar` y categoría nula, con las alternativas disponibles; cualquier sugerencia puede revisarse igualmente. El corte retuvo **80/80** en validación (96,25 % exactitud) y **868/868** en prueba revisitada (87,90 %). En las 216 fotos de validación de clases oficiales fuera de esta taxonomía, **214/216** superaron el corte: no es un detector de productos desconocidos.

| Corte diagnóstico | Cobertura val | Exactitud retenida val | Cobertura test | Exactitud retenida test |
|---:|---:|---:|---:|---:|
| 0,40003076 (activo) | 100,00 % | 96,25 % | 100,00 % | 87,90 % |
| 0,50 | 98,75 % | 96,20 % | 99,65 % | 88,09 % |
| 0,70 | 98,75 % | 96,20 % | 95,74 % | 89,65 % |
| 0,90 | 91,25 % | 97,26 % | 88,82 % | 91,96 % |
| 0,97 | 82,50 % | 98,48 % | 83,06 % | 93,76 % |

Estas cifras no son calibración. El código del histórico 0,70 no se reutilizó; aparece solo como punto comparativo de la curva.

### CPU y artefactos

Intel **Core i5-8300H** (4 núcleos/8 hilos), Windows 11, Torch 2.14.1 CPU con **4 hilos** durante la medición; lote de una imagen, tensor RGB 160×160, **10 calentamientos y 50 repeticiones**, modelo caliente y sin HTTP.

| Operación | Mediana (ms) | P95 (ms) | Tamaño serializado |
|---|---:|---:|---:|
| Lectura de clase mayoritaria | <0,001 | <0,001 | 1 byte para el ID |
| Logística con extracción de color | 7,31 | 8,93 | 14.665 bytes |
| MobileNetV2 congelada, ejecución del tensor | 15,85 | 22,18 | 8.900.081 bytes |
| MobileNetV2 parcial, ejecución del tensor | 21,26 | 26,63 | 8.900.083 bytes |
| Parcial, bytes de imagen → softmax | **23,30** | **29,33** | mismo artefacto |

TorchScript congelado reprodujo logits del modelo evaluado en las 868 fotos, con diferencia absoluta máxima **0,00006056** (`atol=rtol=1e-4`), y también se contrastaron las puntuaciones con la evaluación por características precalculadas. Las dos corridas produjeron **el mismo binario**. Huellas del snapshot final:

| Archivo | SHA-256 |
|---|---|
| `modelo.pt` | `d59d524dabc0d7f72a334eec27d5ab8184a0f3fa1faf9e4b72405cb2225b756c` |
| `evaluacion.json` | `e0652ec629da20d41774af2854c19e5a25509cc2c1e300cc6459aa18f09f8e4d` |
| `vision_protocol.json` | `35d36a60d4cf03a06df20c21163c2ff0c8982c2273bbeaeab4295359e9972d1f` |

## API, pantalla y ejecución

| Ruta bajo `/api/smartretail/v1/catalogo` | Contrato |
|---|---|
| `GET /categorias` | Disponibilidad y taxonomía. |
| `GET /modelo` | Modelo, fuente, métricas, matriz, revisión y latencia. |
| `POST /clasificar` | Multipart `imagen`. Devuelve `sugerencia` con categoría o `revisar` con categoría nula, top-3, motivo y metadatos; cabecera `X-Model-SHA256`. |

El límite es 5 MiB, 20 megapíxeles, JPEG/PNG fijos y al menos 16×16. No basta MIME/extensión. `400` para bytes inválidos, `413` para límites excedidos, `422` para multipart sin `imagen` y `503` para artefacto ausente/incompatible. El upload se procesa para responder; no se escribe en un catálogo ni se conserva la corrección. Starlette puede usar un temporal efímero para multipart; un despliegue público debe configurar límites de cuerpo y tráfico también en el proxy. No se descarga ni entrena durante una solicitud.

**Pantalla:** `/smartretail/catalogacion`. Incluye carga, vista previa, top-3, revisión, corrección/rechazo local, evaluación por clase, matriz y aviso de validación peruana pendiente. No cambia el módulo histórico de prendas.

```powershell
# Desde la raíz. El directorio de paquetes CPU debe ser nuevo o reutilizar el ya aprobado.
$python = '.\backend\.venv\Scripts\python.exe'
$fuentes = 'C:\ruta\a\originales'
$cpu = 'C:\ruta\a\paquetes-cpu-vision'
& $python -m pip install --target $cpu --no-deps -r ml/smartretail/requirements-vision-cpu.txt
$env:PYTHONPATH = "$cpu;backend"
& $python -B -m ml.smartretail.verify_sources --root $fuentes --module M3
& $python -B -m ml.smartretail.vision_train --root $fuentes --output data/smartretail/frescos-v1
$env:OMP_NUM_THREADS = '4'
& $python -m uvicorn app.main:app --app-dir backend --port 8000
# En otra terminal:
npm.cmd --prefix frontend run dev
```

El backend debe tener las dependencias de `backend/requirements.txt` y las dependencias transitivas normales de Torch ya instaladas para usar `--no-deps`; en un entorno nuevo, instala la pareja con sus dependencias (`pip install -r ...`, sin `--target --no-deps`). Para reproducir la corrida: NumPy 2.5.5, Pillow 13.0.0 y scikit-learn 1.9.1. Usar un directorio nuevo si existe la salida y, si cambia la ubicación, configurar `SMARTRETAIL_FRESH_DIR`. Abrir `http://localhost:5173/smartretail/catalogacion`. Se generan `modelo.pt` TorchScript, `evaluacion.json` y `manifest.json`. Mantenerlos locales y de solo lectura para el servicio: un hash verifica integridad frente a un manifiesto confiable, no autentica archivos de terceros.

Para pruebas con fotografías reales, define `SMARTRETAIL_GROCERY_ROOT` con la carpeta de insumos. Playwright usa por omisión la foto de ejemplo `frontend/public/ejemplos-frescos/manzana.jpg` (ver *Fotos de ejemplo*); `SMARTRETAIL_GROCERY_SMOKE_IMAGE` permite sustituirla por otra foto. Ejecuta `npm.cmd --prefix frontend run test:e2e -- smartretail-fresh` con servicios activos.

```powershell
$env:SMARTRETAIL_GROCERY_ROOT = $fuentes
& $python -B -m unittest ml.tests.test_products ml.tests.test_smartretail_fresh -v
```

### Verificación

- **258 Python aprobadas** con la pareja CPU, incluyendo 24 de imágenes históricas, 8 de M3 y las regresiones de M1, M2, M4, M5, CommerceAI y Perú Compras. No se excluyeron tests de Python en esa corrida. Después, las 8 de M3 volvieron a pasar con el snapshot final instalado.
- Con Torch **2.15.0+cpu** del backend, se reprodujeron la matriz y cobertura de las **868** fotos oficiales y se observó `revisar` en dos fotografías fuera de la taxonomía (plátano y leche de Grocery). Eso no generaliza la detección: las otras 214 superaron el corte.
- TypeScript/Vite aprobó con el aviso previo de tamaño del paquete principal. Docker Compose no se probó: Docker no está disponible en el equipo.

**45 comprobaciones Playwright aprobadas:** 8 de M3 en Edge en `desktop` (1440×1000), `compact-desktop` (1024×900), `tablet` (768×1024) y `mobile` (375×812), más 37 regresiones en `desktop` (29 históricas y 8 de M1/M2/M4/M5). El flujo de M3 usa una foto oficial de Grocery, backend real y auditoría axe; para el caso de modelo ausente simula solo el estado del catálogo, no una predicción.

## Reproducción en un segundo equipo

El 29 de noviembre de 2026 se repitió la corrida completa en un **AMD Ryzen 5 3600** (Windows 11). Se usaron las mismas
fuentes (2/2 verificadas por tamaño y SHA-256), la misma pareja Torch 2.14.1+cpu / torchvision 0.29.1+cpu en una carpeta
aislada, NumPy 2.5.5, Pillow 13.0.0, scikit-learn 1.9.1 y 4 hilos. La auditoría del ZIP coincidió exactamente
(914/80/868 por clase, sin duplicados ni candidatos dHash).

| Método | F1 macro val (i5-8300H) | F1 macro val (Ryzen 5 3600) | F1 macro test (i5) | F1 macro test (Ryzen) |
|---|---:|---:|---:|---:|
| Mayoría | 0,0539 | 0,0539 | 0,0603 | 0,0603 |
| Logística RGB | 0,3375 | 0,3375 | 0,4543 | 0,4543 |
| MobileNetV2 congelada | 0,8928 | 0,8928 | 0,8392 | 0,8392 |
| MobileNetV2 parcial | 0,9322 | **0,8493** | 0,8485 | 0,8444 |

- **Mayoría, logística y cabeza congelada se reprodujeron exactamente.**
- **El ajuste parcial no se reprodujo.** Su F1 en validación por semilla fue 0,8493 / 0,9163 / 0,9396, frente a
  0,9322 / 0,9196 / 0,9237. El ajuste del backbone en CPU no es determinista entre microarquitecturas, y con 80 fotos de
  validación (cinco por clase en cuatro categorías) unas pocas fotos cambian la métrica.
- **Con la semilla principal, la regla congelada eligió aquí la cabeza congelada.** No se modificó el protocolo para
  forzar la elección anterior.

Snapshot resultante, instalado para la demo en este equipo:

| | Valor |
|---|---|
| Modelo | `mobilenet_congelada` |
| Umbral de revisión | 0,41570485 |
| Cobertura, validación | 80/80 (92,50 % de exactitud) |
| Cobertura, test revisitado | 863/868 (86,91 % de exactitud) |
| Fotos fuera de la taxonomía que superan el corte | 204 de 216 |
| Paridad TorchScript | Error máximo de 0,0000429 en los logits |
| Latencia de bytes a softmax | Mediana 13,9 ms, P95 15,6 ms |
| SHA-256 de `modelo.pt` | `1a25ece1bef2dcf07052dedd71cb1b365d4bf32acdb03485745c1efcc7506362` |

Consecuencias:

- **Qué modelo se instala depende del equipo** en que se entrene. El backend no fija un modelo concreto: valida el
  conjunto `modelo.pt` + `evaluacion.json` + `manifest.json`, y la pantalla muestra el modelo elegido y sus métricas.
  Para tener el mismo binario en varios equipos, copia la carpeta `frescos-v1` aprobada en vez de reentrenar.
- **La prueba con foto real ya no depende de un modelo concreto.** `test_real_photo_matches_torchscript_and_model_header`
  exigía que `Banana_002` de validación quedara bajo el corte, algo propio del snapshot anterior. Ahora busca una foto de
  validación fuera de la taxonomía que el modelo instalado puntúe por debajo de su umbral.
- **Resultados de las pruebas con este snapshot:**
  - Python: 8/8 de M3.
  - Playwright: 12/12 de M3 (3 casos × 4 tamaños).

## Fotos de ejemplo

`frontend/public/ejemplos-frescos/` incluye seis fotos **sin modificar** del test oficial de Grocery (licencia MIT),
con su atribución en `LICENSE`: manzana, naranja, pera, pimiento, papa y tomate. Se eligieron entre las que el modelo
clasifica correctamente y se revisaron a mano: no aparecen personas. La pantalla las ofrece como botones de prueba y
Playwright las usa sin necesidad de extraer fotos del ZIP.

Son fotos del test, así que **no sirven como evidencia de rendimiento**: solo demuestran el flujo. Es una excepción
deliberada a la regla de no versionar fotos, limitada a fotos del dataset con licencia MIT.

## Protocolo opcional para evaluación externa peruana

Obtener autorización de tiendas y participantes; evitar personas, ubicaciones identificables y metadatos innecesarios. Etiquetar con dos revisores y conciliar discrepancias de categoría; mantener una categoría separada para objetos fuera del alcance (incluidos camote, sandía, otros cítricos y empaques). Cubrir varias tiendas, ejemplares, dispositivos, fondos, iluminación y oclusiones. La separación entre ajuste y prueba se hace por tienda/sesión/ejemplar, no por foto aleatoria; sellar el conjunto externo antes de ver resultados y no reajustar con ese conjunto. Medir F1 macro, recall y tamaño por clase, errores naranja–satsuma, cobertura y exactitud retenida, y proporción de objetos fuera de taxonomía que recibieron sugerencia. Analizar incertidumbre agrupada por sesión. **No hay resultados locales ni afirmación de detección universal OOD.**
