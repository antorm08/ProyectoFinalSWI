# M2 · Pronóstico del mercado peruano

**SmartRetail Perú · Fase 1.** La aplicación muestra el histórico y la proyección puntual mensual de dos indicadores agregados. Apoya la lectura de tendencias y estacionalidad; **no predice ventas de un establecimiento individual**. Cada indicador se prepara, evalúa, selecciona y sirve por separado. Esta entrega es una demo académica retrospectiva, no una validación operativa en tiempo real.

## Fuentes y controles

| Indicador | Variable y unidad servida | Cobertura verificada | Última observación |
|---|---|---|---:|
| `produce_ciiu_4711` | Ventas nominales de supermercados e hipermercados, clase 4711 de PRODUCE, **millones de soles** | 2014-01–2026-08, **152 meses** | 2.246,40 |
| `bcrp_pn01767am` | Índice mensual del sector comercio, BCRPData `PN01767AM`, **puntos de índice (2007 = 100)** | 1994-01–2026-09, **393 meses** | 229,60 |

El [manifiesto de fuentes](sources.json) fija URL, SHA-256, formato, fecha de descarga y condiciones de uso. El CLI valida los originales locales o los descarga a un directorio nuevo y los verifica antes de publicarlos en él. El XLS corresponde al anexo de agosto de 2026; `fecha_publicacion` recoge la fecha de la página del boletín, no la publicación de cada dato. Para BCRP se conserva la fecha de actualización declarada para el código. No se redistribuyen los originales de PRODUCE.

`market_data.py` valida la hoja `Nivel de Ventas  por CIIU`, seis columnas CIIU y `TOTAL`; normaliza los meses, ignora las filas anuales y convierte miles de PEN a millones. Se conciliaron **152 totales** con diferencia máxima de **1,87 × 10⁻⁹ miles de PEN** (tolerancia: 1 mil). En BCRP verifica `config.series`/orden, toma solo el índice y no rellena `n.d.`. En ambos indicadores el snapshot fijado tiene **cero faltantes, huecos y duplicados**. Se rechazan valores no numéricos/no positivos, errores de escala, cobertura inesperada o la anomalía `23` incompatible con el total en el anexo anterior. `--previous` compara contra un directorio previo explícito de `*.series.json`, rechaza pérdida de meses, cambio de unidad y revisiones >15 %, y registra las diferencias. El 15 % es un filtro de revisión, no una prueba estadística. La corrida v1 **no afirma haber contrastado vintages completos**.

## Evaluación offline y regla de selección

La [configuración](market_protocol.json) se escribió antes de ajustar esta corrida. Se usaron ventanas mensuales expansivas, con al menos 24 observaciones disponibles en cada origen:

1. **Principal:** los mismos meses objetivo por horizonte (desde enero de 2023 hasta el final de cada serie); solo datos hasta `objetivo − h`. Snapshot revisado, sin reconstrucción de las fechas reales de disponibilidad.
2. **Rezago simulado:** mismos objetivos; el último dato usado es `objetivo − h − 1`. La predicción usa `h+1` pasos desde dicho dato. Simula retraso, no usa vintages históricos.
3. **Choque:** enero de 2020 a diciembre de 2021, sin rezago simulado. Sensibilidad descriptiva fuera de la regla de selección.

Referencias: último dato, mismo mes del año anterior y promedio de los últimos tres meses. Candidatos: Holt-Winters multiplicativo con tendencia aditiva amortiguada; ETS de espacio de estados `ETS(A,Ad,A)`; SARIMA `(0,1,1)(0,1,1)[12]` sin regresores. Los tres se ajustaron en una escala relativa a la mediana del prefijo, devolviendo resultados a la unidad original. No se mezclaron unidades ni se imputaron observaciones.

La selección compara cada candidato contra el mejor baseline **por escenario y horizonte**. Exige ≥5 % de mejora MAE a h=1 principal, mejorar en al menos dos horizontes principales, no degradarse más de 5 % en ningún horizonte principal ni con rezago, y cero ajustes fallidos en ambos escenarios. Entre candidatos elegibles gana MAE h=1, luego h=2; si ninguno cumple se usa la referencia con menor MAE h=1, **como modelo seleccionado explícito**, no como sustituto de un archivo ausente. Cada fallo de ajuste se guarda por origen y candidato, y no se imputa al calcular métricas. MASE promedia el error absoluto dividido por la media de diferencias estacionales absolutas del entrenamiento de ese origen. Sesgo = pronóstico menos observado.

### Resultados reales de la ventana principal

Cada celda es **h1 / h2 / h3**. MAE, RMSE y sesgo conservan la unidad del indicador; MASE no tiene unidad. Las métricas de candidatos con fallos solo representan sus pronósticos válidos y no son directamente comparables como si cubrieran todos los meses.

**PRODUCE · millones de soles:**

| Modelo | MAE | RMSE | MASE | Sesgo | Evaluados | Fallidos |
|---|---|---|---|---|---|---|
| Último valor | 229,15 / 239,81 / 209,12 | 352,69 / 376,91 / 330,14 | 2,23 / 2,34 / 2,04 | 4,10 / −8,44 / −17,06 | 44 / 44 / 44 | 0 / 0 / 0 |
| Ingenuo estacional | 140,62 / 140,62 / 140,62 | 159,76 / 159,76 / 159,76 | 1,36 / 1,36 / 1,37 | −128,37 / −128,37 / −128,37 | 44 / 44 / 44 | 0 / 0 / 0 |
| Promedio de tres meses | 167,66 / 157,04 / 138,30 | 279,13 / 277,62 / 261,57 | 1,63 / 1,53 / 1,35 | −7,13 / −19,48 / −30,80 | 44 / 44 / 44 | 0 / 0 / 0 |
| **Holt-Winters** | **64,77 / 76,26 / 81,44** | 81,50 / 99,76 / 106,65 | 0,63 / 0,74 / 0,80 | −10,69 / −17,03 / −21,54 | 44 / 44 / 44 | 0 / 0 / 0 |
| ETS | 75,83 / 83,21 / 90,66 | 96,84 / 113,46 / 118,44 | 0,74 / 0,81 / 0,88 | −12,49 / −17,40 / −25,44 | 44 / 44 / 44 | 0 / 0 / 0 |
| SARIMA | 70,00 / 78,64 / 83,05 | 88,47 / 102,11 / 106,65 | 0,68 / 0,77 / 0,81 | −10,27 / −15,95 / −13,70 | 43 / 42 / 42 | 1 / 2 / 2 |

**BCRP · puntos de índice:**

| Modelo | MAE | RMSE | MASE | Sesgo | Evaluados | Fallidos |
|---|---|---|---|---|---|---|
| Último valor | 12,84 / 11,64 / 17,56 | 16,67 / 14,42 / 21,19 | 1,77 / 1,60 / 2,41 | −0,60 / −1,67 / −2,36 | 45 / 45 / 45 | 0 / 0 / 0 |
| **Ingenuo estacional** | **7,01 / 7,01 / 7,01** | 7,82 / 7,82 / 7,82 | 0,97 / 0,97 / 0,97 | −7,01 / −7,01 / −7,01 | 45 / 45 / 45 | 0 / 0 / 0 |
| Promedio de tres meses | 12,81 / 15,76 / 18,20 | 14,98 / 17,54 / 20,88 | 1,76 / 2,17 / 2,50 | −1,54 / −2,28 / −2,78 | 45 / 45 / 45 | 0 / 0 / 0 |
| Holt-Winters | 5,54 / 7,66 / 9,14 | 6,90 / 9,60 / 11,52 | 0,76 / 1,05 / 1,26 | −1,23 / −1,83 / −2,03 | 44 / 44 / 44 | 1 / 1 / 1 |
| ETS | 3,37 / 5,16 / 6,45 | 4,08 / 5,77 / 7,35 | 0,46 / 0,71 / 0,89 | −0,91 / −1,64 / −2,48 | 45 / 45 / 45 | 0 / 0 / 0 |
| SARIMA | 2,72 / 2,96 / 4,02 | 3,79 / 4,38 / 5,54 | 0,37 / 0,41 / 0,55 | −0,37 / −0,59 / −0,94 | 44 / 44 / 44 | 1 / 1 / 1 |

- **PRODUCE: Holt-Winters.** Frente a 140,62 de la referencia a h=1, el MAE bajó a 64,77 (≈54 %). Sus MAE con rezago fueron 76,26 / 81,44 / 77,26, sin fallos. ETS también pasó la regla, pero su MAE principal fue superior en los tres horizontes.
- **BCRP: ingenuo estacional.** ETS fue mejor que la referencia en la ventana principal, pero con rezago a h=3 dio **7,53 vs. 7,01**, una degradación de ≈7,4 %. Holt-Winters y SARIMA tuvieron fallos y no pasaron. Se conserva el sesgo negativo del baseline explícitamente: no afirmar que es el de menor error en todos los escenarios. En el choque 2020–2021 su MAE a h=1 fue **29,48**, frente a **18,44** del último valor.
- **No hay prueba nueva independiente del piloto:** las ventanas se reutilizaron, y la optimización escalada y la regla de convergencia hacen que las cifras no sean una repetición literal del piloto. No se publican intervalos ni cobertura de intervalos. A futuro: archivar vintages reales, validar evidencia nueva y hacer sensibilidad a la fecha inicial y al cambio muestral de 2016.

## Artefactos, backend y pantalla

El exportador genera localmente `manifest.json`, dos `*.json` para servicio y dos `*.evaluation.json` con métricas de tres escenarios y pronósticos/errores por origen. Los artefactos contienen serie, corte, fuente, versión, configuración, métricas y pronóstico **precalculado** desde el corte, regenerable con el mismo pipeline. No se guarda un estimador serializado ni se ajusta nada por HTTP. El servicio valida hashes y el esquema de los bytes consumidos, cobertura, unidad, fechas de proyección y consistencia de la comparación. El directorio de snapshots es una **raíz local de confianza**: proteger manifiesto y datos contra escritura no autorizada; verificar hashes al transportar. Un checksum en un manifiesto que alguien puede editar no autentica a su autor.

| Evidencia de la corrida `market-v1` | SHA-256 |
|---|---|
| `manifest.json` | `6daf27ecc92c5e6fa140da5233f8365b7b8be4f4990d347ccabe4b4218a9cd36` |
| PRODUCE · servicio | `d073a0ec08cf02ecf2bbd5cfb2b8332aebf51ac2898c069b3c7b494443df382b` |
| PRODUCE · evaluación | `42dc6fe38fcf61b98ee59c6d4cb2c1f6c35fe87f6b2f40ac4685c5d7d7a89b0e` |
| BCRP · servicio | `c5a47213ec08d9d085f0fbff086023e29f11629e0db06d494a4658fcafcea26a` |
| BCRP · evaluación | `8e41f45f843d1957cc2988788d82abbf68853559e7d4bf8ce2994b8b33b77818` |

La API publica las rutas bajo `/api/smartretail/v1/mercado`:

| GET | Entrada y salida |
|---|---|
| `/indicadores` | Catálogo de ambos indicadores con disponibilidad verificada, unidad, último mes/modelo o motivo de indisponibilidad. |
| `/historico` | `indicador` y `historico_meses` 12–120 (36 por defecto) → histórico, unidad, corte y metadatos. |
| `/pronostico` | Parámetros anteriores y `horizonte_meses` 1–3 (1 por defecto) → histórico, `h` puntos futuros con `inferior/superior: null`, modelo/configuración, referencia, métricas de los tres escenarios y observado vs. pronosticado por horizonte. |

`404`: indicador desconocido. `422`: horizonte o histórico inválido. `503`: snapshot ausente/incompatible, sin proyección ni datos sintéticos. `SMARTRETAIL_SNAPSHOT_DIR` permite seleccionar otro directorio aprobado. El valor predeterminado es `data/smartretail/market-v1`.

La pantalla **`/smartretail/mercado`** (también accesible desde `/smartretail` y el menú) muestra ambos selectores, cobertura, fuente, unidad, fecha de corte y algoritmo. La línea observada es continua, la proyectada discontinua; hay tablas de histórico, futuro y evaluación, y un gráfico separado para el backtest. El dashboard histórico sigue en `/`. No se alteran endpoints históricos. Por ejemplo, con el corte vigente la proyección PRODUCE para 2026-09/10/11 es **2.082,86 / 2.185,02 / 2.234,34 millones de PEN**; BCRP para 2026-10/11/12 es **215,87 / 199,81 / 224,78 puntos**. Son pronósticos anclados en los cortes, no cifras observadas más recientes.

## Ejecución y comprobación

Desde la raíz, con Python 3.12.10 y un entorno **offline** separado para generar snapshots:

```powershell
python -m venv .venv
$ml = '.\.venv\Scripts\python.exe'
& $ml -m pip install -r ml/smartretail/requirements-market.txt
# Usar una carpeta externa nueva para descargar (o reutilizar los dos archivos verificados):
$fuentes = Join-Path $env:LOCALAPPDATA ("Temp\opencode\smartretail-M2-" + [guid]::NewGuid())
& $ml -B -m ml.smartretail.market_data --root $fuentes --download
# Opcional: exportar las series y estadísticas de normalización a carpeta nueva
& $ml -B -m ml.smartretail.market_data --root $fuentes --output data/smartretail/normalized-v1
# Ejecutar solo si market-v1 no existe; para otra corrida, usar otro directorio.
& $ml -B -m ml.smartretail.market_evaluation --root $fuentes --output data/smartretail/market-v1
```

No se modifica el entorno de servicio para añadir `xlrd`. Con el backend y frontend de CommerceAI instalados:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
# Otra terminal:
npm.cmd --prefix frontend run dev
```

Abrir `http://localhost:5173/smartretail/mercado`. Comprobar `http://localhost:8000/api/smartretail/v1/mercado/indicadores`. Compose no requiere cambios de configuración si el snapshot está en `data/smartretail/market-v1`: la raíz `data/` ya se monta en `/data:ro`. No se probó Compose en este equipo, donde `docker` no está disponible.

Para el smoke Python con datos reales, fijar `$env:SMARTRETAIL_SOURCE_ROOT = $fuentes` y ejecutar los tests de datos/evaluación con un Python que tenga las dependencias offline. Ejecutar `ml.tests.test_smartretail_market_api` con FastAPI y `httpx` instalados, y `npm.cmd --prefix frontend run test:e2e -- smartretail-market` con API local y ambos snapshots. Los tests de API con snapshot son optativos en un clon sin archivos; los Playwright de M2 **requieren** ambos indicadores reales y no simulan sus valores.

### Evidencia de verificación

| Comprobación | Resultado |
|---|---|
| Descargar las dos fuentes con `market_data --download` | Descarga independiente en directorio nuevo; ambos SHA coincidieron con el manifiesto. |
| Normalización y conciliación | 152 meses PRODUCE y 393 BCRP; el parser rechazó el anexo anterior de enero de 2026 por una discrepancia de 3.237.742 miles de PEN. La comprobación de revisiones se probó también con solapamiento completo y casos incompatibles controlados. |
| Regenerar `market-v1` en otro directorio, mismo entorno | Mismo SHA-256 del manifiesto y mismas huellas de los dos artefactos de servicio y sus evaluaciones. No se asume identidad binaria entre plataformas. |
| Python | **197 aprobadas** con datos reales: 177 históricas, 6 del verificador y 14 nuevas de M2. `ml/tests/test_products.py` quedó excluido por la incompatibilidad preexistente de Torch/torchvision; el servicio histórico de imágenes sí se ejercitó en navegador. |
| Playwright | **37 aprobadas**: 31 en escritorio (29 históricas y 2 M2) y 6 de M2 en móvil/tableta/escritorio compacto. Los flujos reales comparan valores API/tabla para ambos indicadores y horizontes, comprueban ambos gráficos, accesibilidad axe y un `503` simulado sin resultados. |
| TypeScript/Vite | Compilación aprobada; persiste el aviso de tamaño del bundle principal. La vista nueva carga en un chunk separado. |

### Mapa de archivos de esta fase

- **Datos/ML:** `ml/smartretail/market_data.py`, `market_evaluation.py`, `requirements-market.txt` y [market_protocol.json](market_protocol.json). Se reutilizan `sources.json` y `verify_sources.py` de Fase 0.
- **API:** `backend/app/smartretail/market_contract.py`, `backend/app/services/smartretail/market.py`, `backend/app/api/routes/smartretail/market.py`; registro aditivo en `backend/app/main.py`.
- **Interfaz:** `frontend/src/api/smartretail.ts`, `frontend/src/pages/smartretail/Market.tsx`; cambios puntuales de transporte y navegación en `frontend/src/api/client.ts`, `frontend/src/App.tsx` y `frontend/src/components/Layout.tsx`.
- **Pruebas:** `ml/tests/test_smartretail_market_{data,evaluation,api}.py` y `frontend/tests/smartretail-market.spec.ts`. Los originales, las series normalizadas y los artefactos de ejecución no se agregaron a Git.
