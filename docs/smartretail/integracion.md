# Fase 6 · Integración de SmartRetail Perú

**Título académico:** Desarrollo de una plataforma de software inteligente para el análisis comercial y el apoyo a la toma de decisiones de pequeños comercios peruanos.

El inicio se dirige a comerciantes minoristas independientes, pequeños emprendimientos y asesores. Ayuda a localizar e interpretar información económica y empresarial dispersa. Cada herramienta responde una pregunta distinta y funciona sin resultados de los demás módulos.

## Rutas, entradas y salidas

| Navegación | Web | API bajo `/api/smartretail/v1` | Alcance |
|---|---|---|---|
| Inicio | `/`; `/smartretail` redirige a `/` | `GET /estado`, `GET /mercado/pronostico` | Estado de las capacidades, enlaces a los módulos y evolución de un indicador seleccionado. |
| Estimación comercial | `/smartretail/estimacion` | `/estimacion/*` | Actividad, ubicación y características del negocio → referencia de ventas declaradas en PEN o abstención. ENAHO 2024–2025, Ridge log1p, comparación transversal y error alto en la cola superior. [M1](estimacion.md) |
| Pronóstico del mercado | `/smartretail/mercado` | `/mercado/{indicadores,historico,pronostico}` | Indicador y horizonte de 1–3 meses → serie y pronóstico agregados. PRODUCE usa Holt-Winters; BCRP, ingenuo estacional. Evaluación retrospectiva con rezago simulado, sin intervalos ni pronóstico por tienda. [M2](mercado.md) |
| Catalogación inteligente | `/smartretail/catalogacion` | `/catalogo/*` | Foto JPEG/PNG → hasta tres sugerencias revisables de ocho categorías, MobileNetV2 parcial. Hay confusión naranja/satsuma, puntuaciones sin calibrar y detección insuficiente de entradas fuera de dominio; falta validación externa peruana. [M3](catalogacion.md) |
| Perfiles empresariales | `/smartretail/perfiles` | `/perfiles/*` | Cohorte ENAHO → dos perfiles K-Means y centroides PCA. Grupos descriptivos con separación parcial y sensibilidad a la configuración, sin asignación individual. [M4](perfiles.md) |
| Asistente documental | `/smartretail/documentos` | `/documentos/*` | Texto libre o documento/sección oficial → extractos y, para el corpus, citas trazables. TextRank + MMR es provisional; TextRank y Lead-k siguen disponibles. Evaluación humana independiente pendiente, sin OCR ni carga arbitraria de PDF. [M5](documentos.md) |

Las métricas de evaluación siguen en sus pantallas y estudios específicos. El inicio muestra capacidades y valores operativos.

## Arquitectura y disponibilidad

- **Frontend:** React, TypeScript y Tailwind, con rutas cargadas bajo demanda. `App.tsx` separa las rutas; `Layout.tsx` conserva el layout, los iconos, el menú móvil con diálogo y el salto al contenido. `smartretailNavigation.ts` define enlaces y descripciones. `Home.tsx` reutiliza los componentes de `common.tsx`, el cliente HTTP y consultas abortables de `useApiQuery`. `MarketChart.tsx` comparte el gráfico operativo con M2; el inicio ofrece también una tabla.
- **Backend:** FastAPI registra `status.py` como un contrato Pydantic adicional. `/estado` usa los catálogos y cargadores vigentes: comprobaciones de huellas, esquemas y compatibilidad, deserialización de M1 y carga con prueba CPU de M3. No entrena, descarga ni lee fuentes crudas. El gráfico consulta el pronóstico ya exportado por M2. Las verificaciones se aíslan por módulo y por indicador; un error inesperado en una comprobación no convierte toda la respuesta en un 500.
- **Estados:** `disponible`, `parcial`, `ausente`, `invalido` (integridad o compatibilidad) y `no_disponible` (capacidad sin configuración aprobada o no comprobable operativamente). M2 conserva el motivo por indicador. M5 verifica por separado el snapshot oficial y el motor extractivo con un texto corto: si falta o es inválido el corpus, el texto libre sigue operativo. Si falla la prueba del motor compartido, el corpus no se anuncia como procesable. Los enlaces siguen disponibles si falla la consulta de estado, que se puede reintentar.
- **Artefactos:** `data/smartretail/{ventas-enaho-v1,market-v1,frescos-v1,perfiles-enaho-v1,documentos-v1}`. Los directorios se pueden sustituir con `SMARTRETAIL_SALES_DIR`, `SMARTRETAIL_SNAPSHOT_DIR`, `SMARTRETAIL_FRESH_DIR`, `SMARTRETAIL_PROFILES_DIR` y `SMARTRETAIL_CORPUS_DIR`. La documentación por módulo detalla los archivos y sus versiones. El proceso usa los snapshots locales existentes.

### Indicadores observados en la demo

| Indicador | Valor observado | Unidad | Fuente y corte |
|---|---:|---|---|
| Supermercados e hipermercados, CIIU 4711 | 2.246,40 | Millones de soles | PRODUCE, 2026-08 |
| Índice del sector comercio, PN01767AM | 229,60 | Puntos de índice (2007 = 100) | BCRPData, 2026-09 |

El inicio presenta el último valor del indicador elegido, con enlace a su fuente. PRODUCE es la selección inicial; si no está disponible, BCRP se consulta mediante selección explícita. La línea continua representa doce meses observados y la discontinua, tres meses pronosticados; comparten el último mes observado solo como ancla visual. La tabla etiqueta cada punto según su tipo real. La API local también confirmó cinco módulos utilizables, ocho categorías visuales de `frescos-v1` (Grocery Store Dataset) y dos documentos oficiales en `documentos-v1` (INEI y PRODUCE). Las cifras se consultan en ejecución.

## Disposición del código histórico

| Clasificación | Elementos |
|---|---|
| Reutilizado | Layout, iconos, controles, estados de carga/error y cliente HTTP; el gráfico compartido conserva la serie operativa de M2. |
| Independiente / regresión | `frontend/src/pages/Dashboard.tsx` en `/commerceai`; `/retrasos`, `/demanda`, `/productos`, `/vendedores`, `/resenas`, `/peru/montos` y sus contratos y artefactos históricos (Olist, Fashion-MNIST y Perú Compras). `SystemProvider`, `/api/health` y `DemandChart` sirven esas pantallas. |
| Histórico sin uso en la aplicación raíz | `commerceai/` conserva la copia de referencia, con su propio frontend, backend y configuración. Los entrenadores y evaluadores históricos funcionan offline, fuera de las solicitudes web. |
| Candidato a retiro | No se designaron candidatos en esta fase; los duplicados requieren revisar su uso y la cobertura de regresión. |
| Requiere revisión | Validación Docker y de instalación en entorno limpio; evaluación externa visual y humana documental, conforme a sus protocolos. |

## Demo local con el entorno preparado

Ejecutar desde la raíz en dos terminales de PowerShell. Se usó Python 3.12.10 en `backend/.venv` y la pareja CPU verificada `torch==2.14.1+cpu` / `torchvision==0.29.1+cpu` de [M3](catalogacion.md).

```powershell
$base = Join-Path $env:LOCALAPPDATA 'Temp\opencode'
$env:PYTHONPATH = "$(Join-Path $base smartretail-vision-cpu-2141);backend"
$env:OMP_NUM_THREADS = '4'
$env:COMMERCEAI_PERU_RUN = 'peru_2022_2025_v2'  # regresión
$env:COMMERCEAI_MONTOS_RUN = 'm1_montos_v1'    # regresión
.\backend\.venv\Scripts\python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Abrir `http://localhost:5173/`; la API y su esquema están en `http://localhost:8000/api/smartretail/v1/estado` y `http://localhost:8000/docs`. Vite usa `VITE_API_URL` o la base local `http://localhost:8000/api`. Compose monta `data` y los modelos históricos en solo lectura; Nginx reenvía rutas de la SPA a `index.html`. `docker` no está disponible en este entorno; la equivalencia del contenedor no se comprobó.

Para servir la demo con el entorno virtual habitual, la pareja de entrenamiento no es necesaria: con Torch `2.15.0+cpu` y `PYTHONPATH=backend` se comprobó que `/estado` devuelve los cinco módulos como disponibles. La suite completa se ejecutó con la pareja CPU anterior.

## Comandos de verificación

Desde la raíz y conservando las variables del backend:

```powershell
$sources = Join-Path $base 'smartretail-evidence-20261129'
.\backend\.venv\Scripts\python.exe -B -m ml.smartretail.verify_sources --root $sources
$env:SMARTRETAIL_SOURCE_ROOT = $sources
$env:SMARTRETAIL_DOCUMENT_SOURCE_ROOT = $sources
$env:SMARTRETAIL_ENAHO_ROOT = $sources
$env:SMARTRETAIL_GROCERY_ROOT = $sources
$env:PYTHONPATH += ";$(Join-Path $sources deps)"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$py = '.\backend\.venv\Scripts\python.exe'
$userSite = & $py -c 'import site; print(site.getusersitepackages())'
& $py -B -c "import sys; sys.path.append(r'$userSite'); import pytest; raise SystemExit(pytest.main(['ml/tests','-q','-ra','-p','no:cacheprovider']))"
```

El sitio de usuario se agrega al **final** del path para disponer de pytest y PyMuPDF conservando las bibliotecas del entorno virtual (scikit-learn 1.9.1 para M1). Con la API en marcha:

```powershell
$env:SMARTRETAIL_GROCERY_SMOKE_IMAGE = Join-Path $base 'smartretail-grocery-smoke-m3.jpg'
npm.cmd --prefix frontend run test:e2e
npm.cmd --prefix frontend run build
```

Playwright 1.65.1 se ejecutó con Node.js 22.20.0, npm 10.9.3 y Edge 158.0.4370.45 en cuatro tamaños: escritorio (1440×1000), compacto (1024×900), tableta (768×1024) y móvil (375×812). El informe general se genera en `frontend/playwright-report/index.html`. El informe de la ejecución final del inicio quedó en `$base/smartretail-phase6-home-final/report/index.html` y las cuatro capturas en `$base/smartretail-phase6-screenshots/`. Los artefactos de prueba se mantienen fuera de Git.

### Resultados comprobados

- Suite completa de Python: **260 aprobadas, sin fallos, omisiones ni exclusiones**. Incluye el clasificador histórico de Fashion-MNIST y casos de estado con artefacto ausente, corrupto y fallo de procesamiento. Hubo 13 avisos de deprecación de Starlette/TorchScript.
- El verificador offline confirmó las **12/12 fuentes** fijadas. La aplicación no usa esos originales para servir el inicio.
- La comparación OpenAPI contra el commit M3 confirma que se preservan las **31 rutas y 76 esquemas** preexistentes. La única ruta nueva es `GET /api/smartretail/v1/estado`.
- Inicio en Edge: **16/16** en la ejecución final. Cubre entrada alternativa, navegación activa y acceso a los cinco módulos, foco de teclado y Escape, reglas Axe de accesibilidad, dos series verificadas y manejo de fallo de conexión, pronóstico y snapshot parcial.
- Primera corrida general de Edge: **166 aprobadas, 2 fallidas, 0 omitidas** sobre 168 casos. Se corrigió el orden de la prueba de foco, que intentaba verificar el primer Tab después de la redirección. El simulador histórico de montos perdió el contexto de la página durante esa corrida; sus **2/2** casos en tableta pasaron al repetirse.
- La matriz final reúne **172 casos**: 116 de regresión histórica, 40 de las pantallas de los cinco módulos y 16 del inicio integrado, sin exclusiones. `npm.cmd --prefix frontend run test:e2e -- --workers=4` dio **170 aprobadas, 2 fallidas, 0 omitidas**. Dashboard histórico y reseñas en escritorio superaron los 5 s de espera de la carga diferida en Vite y quedaron en el indicador de carga al vencer el plazo. Ambos pasaron en la corrida secuencial original y en la repetición dirigida `npm.cmd --prefix frontend run test:e2e -- commerceai.spec.ts --project=desktop --grep 'Dashboard ejecutivo: ruta|Resumen de rese.as: ruta'` (**2/2**, informe en `$base/smartretail-phase6-regresion-escritorio/report/index.html`). Los 172 casos pasaron entre la corrida completa y la repetición; la corrida de cuatro trabajadores por sí sola no fue un pase íntegro.
- Build de producción aprobado con TypeScript y Vite 6.4.6. Frente al commit M3 compilado por separado, el archivo JS de entrada pasó de **769,24 a 282,66 kB** (gzip **222,06 → 90,40 kB**). El fragmento mayor es ahora Recharts, **396,45 kB** (gzip **109,10 kB**), cargado bajo demanda para el gráfico. El inicio deja de cargar las páginas históricas con la entrada principal. La hoja CSS pasa de **32,15 a 33,35 kB** (gzip **6,66 → 6,82 kB**). El build ya no emite la advertencia de fragmentos de más de 500 kB. Sumando todos los fragmentos de JS emitidos, el tamaño pasa de **813,68 a 825,25 kB**; esas sumas incluyen rutas que no se visitan en el inicio.
- Comprobación en Edge del `dist` servido con `vite preview`: funcionan la redirección de entrada, el gráfico conectado a la API real, el acceso directo a M2 y `/commerceai`. En esa comprobación el navegador aceptó el origen de preview (puerto 4173) mediante un encabezado CORS ajustado solo en el test.
- Git: M3 se registró localmente como `324fbde1852eed9a57913d4f35076d51d23306ef` (`feat(smartretail): implement fresh produce classification`) tras 32 pruebas dirigidas aprobadas. La Fase 6 quedó sin preparar ni comprometer en `rework/smartretail-peru`. Sin push ni merge. El árbol `commerceai/` y la auditoría previa se conservaron.
