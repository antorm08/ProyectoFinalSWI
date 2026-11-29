# M1 · Referencia transversal de ventas minoristas

El módulo aproxima ventas **declaradas del mes anterior** entre personas con actividades minoristas comparables en ENAHO. Su unidad es persona/actividad principal, no empresa inscrita ni panel de tiendas. El resultado es un valor típico condicionado al perfil, en PEN nominales; **no pronostica** ventas futuras, no mide utilidad y no es una garantía ni instrumento para evaluar crédito.

## Fuentes y preparación

Se verificaron los seis ZIP/PDF con el [manifiesto de fuentes](sources.json): módulos 77 y 500 de 2024 y 2025, y ambos diccionarios. `E17T` es «Venta Total Mensual (S/.)» del mes anterior (PDF 2024, p. 470; 2025, p. 364); `999999` es faltante. El Stata que contiene el total es `enaho04-AAAA-1-preg-1-a-13.dta` aunque su nombre sea más estrecho que sus columnas. No se usan filas de detalle de productos del módulo 77 ni se hacen sumas de compras para obtener el objetivo.

[`enaho.py`](../../ml/smartretail/enaho.py) lee miembros Stata exactos de cada ZIP, proyecta columnas por bloques y conserva las claves como texto con ceros iniciales. Utiliza espacio temporal (hasta ~1 GB) para abrir el miembro más grande y no escribe derivados con microdatos en el proyecto. Valida tipos, duplicados persona×actividad en 77 y persona en 500. Para `activida == "1"` une los módulos del mismo año por `conglome,vivienda,hogar,codperso`, con cardinalidad 1:1 comprobada. Exige `p507 ∈ {1,2}`, `e13b == 2` y clase `p506r4` de la división 47 en la tabla oficial de CIIU Rev. 4. `e17t` debe ser entero, no negativo y distinto del centinela; un cero observado sería válido, pero no hubo ceros en la población filtrada. No se recortan ventas altas. La comparación excluye observaciones de hogares presentes en el módulo 500 de **todo 2024** por clave de hogar anual o clave de marco (`nconglome`, vivienda y hogar cuando válida). Las coincidencias son conservadoras, no un enlace longitudinal verificado.

| Etapa | 2024 | 2025 |
|---|---:|---:|
| Módulo 77 (filas de actividades) | 19.637 | 18.737 |
| Módulo 500 (personas) | 85.992 | 84.853 |
| Actividades principales | 15.226 | 14.747 |
| Sin cruce de empleo | 0 | 0 |
| Empleador/independiente | 15.226 | 14.747 |
| Compra y venta de mercaderías | 5.540 | 5.387 |
| CIIU división 47 | 4.890 | 4.734 |
| Ventas y predictores válidos | 4.890 | 4.734 |
| Observaciones excluidas por hogar coincidente | — | 1.314 |
| **Cohorte final** | **4.890** | **3.420** |
| Dentro de soporte (OOF / retrospectiva) | 4.495 (91,9 %) | 3.255 (95,2 %) |

**Predictores obligatorios:** antigüedad (`e6a×12 + e6b`); personas ocupadas incluida la persona titular (`e8a`); meses operados en los últimos doce (`e9a`); registro (`e1`), cuentas (`e1b`), lugar (`e2`), clase `p506r4` y departamento (dos primeros dígitos de `ubigeo`). Se validan códigos, componentes y centinelas antes del ajuste. Los ocho campos son obligatorios, no hay opcionales en v1. Meses operados y antigüedad son preguntas retrospectivas distintas de encuesta; no se impone una desigualdad entre respuestas redondeadas. Las combinaciones con pocos antecedentes se marcan fuera de soporte.

**Excluidos:** compras y utilidades contemporáneas, derivados de ventas, claves, detalle de UBIGEO y ponderadores. `e3`/`e4a5` son tenencia e internet del local; se diagnosticaron **1.614 / 1.514** saltos estructurales por `e2∈{1…5}`, sin respuestas incompatibles observadas. No se preguntan en el formulario ni se imputan como «no». `factora07` se utiliza solo en sensibilidad. No se publican filas o identificadores.

**Reutilización futura:** M4 puede importar el lector, validación de claves, cruce principal y control de hogares por cohorte; deberá definir su propia población, variables y tratamiento de saltos antes de construir agregados. No reutilizar el filtro de objetivo ni el pipeline supervisado como definición de perfiles. Aquí no se inició M4.

## Protocolo congelado y selección

[Protocolo v1](sales_protocol.json), fijado antes de comparar. Desarrollo ENAHO 2024 con cinco `GroupKFold` de conglomerado del marco (anual como respaldo); no se divide un hogar. Los escaladores, codificadores, medianas, umbrales de soporte y P95 se calculan exclusivamente en cada entrenamiento. Se evaluaron tres medianas: global, por lugar y por `grupo CIIU de 3 dígitos × lugar × registro`; para menos de 30 observaciones la última recurre a lugar y luego a global. Ese respaldo es solo una referencia experimental, **no** un fallback HTTP.

Candidatos de configuración fija: Ridge (`α=10`), HistGradientBoosting y regresión cuantílica mediana. Todos usan `log1p(e17t)`, escalado de numéricos y one-hot con agrupación de niveles `<20`, aprendidos por pliegue. No hubo ajuste de hiperparámetros con el 2025. La inversa del candidato se trunca en cero: `max(0, exp(pred)−1)`. Ridge calcula una media condicionada en escala log; revertirla apunta a una referencia geométrica, **no** a la media aritmética ni garantiza una mediana condicional calibrada.

En 2024 se exige ganar al mejor baseline por MAE en ≥3/5 pliegues y mejorar MAE ≥2 %, sin empeorar RMSE >8 %, MAE ponderado >3 % ni MAE de la cola >5 %. Entre candidatos a ≤2 % del mejor MAE se prefiere Ridge, cuantílica y luego HGB por simplicidad. Se fijó una segunda compuerta con los mismos límites en 2025 **sin reordenar candidatos**. ENAHO 2025 fue visto durante viabilidad: las cifras son retrospectivas, no evaluación en una ola intacta.

### Resultados observados

**2024 OOF:** MAE en 4.495 observaciones con soporte: global 2.250,51; lugar 2.150,84; comparables 2.091,30; Ridge 1.957,98; HGB 1.935,39; cuantílica 1.978,21. Los tres candidatos ganaron 5/5 pliegues al comparador por MAE. Ridge pasó todos los límites y quedó a **1,17 %** del menor MAE de 2024; se seleccionó por simplicidad, no por ser el mínimo absoluto.

**2025 retrospectiva:** 3.255 observaciones con soporte común, salvo cola de 170 observaciones a partir del P95 2024 (S/ 10.238,70). Sesgo = estimado − observado. Valores de error en PEN.

| Método | MAE | RMSE | MedAE | R² | Sesgo | MAE ponderado | MAE cola |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mediana global | 2.377,32 | 5.831,08 | 989,00 | −0,085 | −1.631,70 | 2.561,01 | 19.079,44 |
| Mediana por lugar | 2.269,42 | 5.663,41 | 850,00 | −0,023 | −1.510,55 | 2.445,23 | 18.336,25 |
| Mediana por comparables | 2.187,88 | 5.555,59 | 817,00 | 0,015 | −1.455,32 | 2.367,78 | 17.828,79 |
| **Ridge** | **2.060,25** | 5.288,94 | **774,25** | 0,107 | −1.283,24 | 2.240,17 | 16.190,68 |
| HistGradientBoosting | 2.061,05 | 5.264,57 | 799,72 | 0,116 | −1.245,57 | 2.231,46 | 16.131,85 |
| Regresión cuantílica | 2.082,59 | 5.370,10 | 783,07 | 0,080 | −1.343,44 | 2.245,75 | 16.853,15 |

Ridge mejoró el MAE **5,83 %** (ponderado, 5,39 %) frente a la mejor mediana de desarrollo. El remuestreo descriptivo por conglomerado en 2025 (500 réplicas) dio percentiles 2,5/97,5 de la diferencia de MAE de **−162,83 y −94,38 PEN**; no es inferencia completa del diseño muestral ni un intervalo de predicción. En toda la cohorte, sin aplicar la abstención (solo diagnóstico), MAE 2.091,44; se abstuvo para **165/3.420** perfiles.

- **Cola:** sesgo −16.178,95 PEN, subestimación en **169/170** observaciones. El menor error relativo frente al baseline no soluciona la cola. La desviación estándar de las referencias Ridge (S/ 1.626,44) supera a la de la mediana por comparables (S/ 1.033,94), pero sigue siendo muy inferior a la dispersión de ventas: R² 0,107.
- **Subpoblaciones:** MAE 1.929 (n=1.290) en CIIU 4721 y 3.940 (n=370) en CIIU 4781; 1.530 (n=981) en habitaciones del hogar y 4.288 (n=308) en local fijo de mercado. El reporte local incluye segmentos por clase, lugar y departamento con n≥20. No es representatividad garantizada por región, ni evaluación de equidad.
- **Sensibilidad a ponderadores:** el ajuste ponderado diagnóstico dio MAE ponderado 2.235,03 y MAE simple 2.064,74. Se mantuvo el ajuste no ponderado seleccionado; usar `factora07` no reconstruye por sí solo estratos, no respuesta, panel ni inferencia poblacional.
- **Faltantes:** no hubo campos obligatorios inválidos tras la selección en los dos snapshots. El diagnóstico Ridge entrenado sin registro/cuentas elevó el MAE a 2.127,58. No equivale a evaluar omisiones reales aleatorias; en producción se rechazan faltantes en vez de inventarlos.
- **Inversa:** el factor de Duan, estimado sobre los residuos de entrenamiento, redujo el sesgo global a +65,53 PEN y el MAE de la cola a 13.435,35, pero empeoró MAE global a 2.345,70 y MedAE a 1.270,46. No se eligió como referencia típica.

## Soporte y contrato

Categorías con al menos **20** observaciones de ajuste para no codificar niveles extremadamente raros como si tuvieran evidencia propia; cruce `CIIU3 × lugar` con al menos **30**, coherente con la mediana agrupada y la propuesta de Fase 0. Son umbrales operativos conservadores, no niveles calibrados de confianza. Numéricos dentro de P1–P99 de ajuste (percentil más cercano): **1–480 meses** de antigüedad, **1–4** personas, **1–12 meses** operados. No se publican conteos de celdas pequeñas. Un CIIU oficial sin suficientes datos (por ejemplo 4711), un cruce escaso o un extremo dentro del rango sintáctico pero fuera de soporte devuelve `sin_soporte` sin cifra; no se extrapola ni se imputan campos. El soporte agregado no certifica que exista la combinación exacta de todos los atributos.

| Ruta bajo `/api/smartretail/v1/estimacion` | Contrato |
|---|---|
| `GET /catalogos` | Disponibilidad, etiquetas y categorías admitidas, rangos numéricos de soporte. |
| `GET /modelo` | Modelo, referencia, métricas 2024/2025 (común, ponderada, cola y todas las filas), cobertura y avisos. |
| `POST /ventas-referencia` | Ocho campos obligatorios. `estimado` con referencia PEN, cohorte y soporte agregado, o `sin_soporte` con cifra nula y motivos. `422` si es inválido; `503` si falta o es incompatible el artefacto o no hay modelo aprobado. |

`/smartretail/estimacion` consulta el catálogo real, no preselecciona categorías y presenta los baselines y avisos. Perfil de prueba (no representa a una persona): CIIU 4721, Lima, 36 meses, 1 persona, 12 meses operados, habitaciones de la vivienda, sin registro y sin cuentas: **S/ 694,52**. Cambiar a 20 personas devuelve `sin_soporte`.

## Ejecución y artefactos

Desde la raíz, con el entorno local de backend y los seis originales en una carpeta externa:

```powershell
$fuentes = 'C:\ruta\a\originales'
$python = '.\backend\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'backend'
& $python -B -m ml.smartretail.verify_sources --root $fuentes --module M1
& $python -B -m ml.smartretail.sales_evaluation --root $fuentes --output data/smartretail/ventas-enaho-v1
& $python -m uvicorn app.main:app --app-dir backend --port 8000
# En otra terminal:
npm.cmd --prefix frontend run dev
```

Usar otro directorio si ya existe la salida; `SMARTRETAIL_SALES_DIR` indica al backend cuál servir. El exportador genera `evaluacion.json`, `manifest.json` y, solo si pasa las compuertas, `modelo.joblib`. No contiene microdatos: solo el pipeline Ridge/transformadores ajustados, agregados, catálogo, protocolo, cobertura, colas, segmentos y versiones. Validación de SHA-256 y dependencias exactas (scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, joblib 1.6.0). SHA-256 del pipeline: `5f580d653721b48115052cdaf647d721113613f61c3236864de5235063f02f9e`. El manifiesto local es un punto de confianza, no una firma: no instalar joblib de terceros y montar datos de solo lectura para el servidor. La API no lee Stata ni ajusta modelos.

Para pruebas con los originales, fija `$env:SMARTRETAIL_ENAHO_ROOT=$fuentes` y ejecuta `& $python -B -m unittest ml.tests.test_smartretail_sales -v`. Con servicios iniciados ejecuta `npm.cmd --prefix frontend run test:e2e -- smartretail-sales`. Reproducir con una ola no vista antes de ampliar el uso; considerar reformulación por tramos o grupos agregados si se requiere precisión en negocios con ventas altas. No se publican intervalos, no se corrige inflación y no se declara causalidad.

### Verificación

- Las corridas del evaluador produjeron la misma huella del pipeline Ridge. Los seis hashes de insumos y los conteos se reconfirmaron con Stata real. SHA-256 del informe instalado: `b0ebd8fe2b7299e876c354391b7ce4d06f59aef884d124ee0762a7ede69780b9`; tres pruebas de API pasaron nuevamente con esa edición.
- **218 pruebas Python aprobadas**, incluidas diez de M1 y las regresiones de M2, M5 y CommerceAI. `ml/tests/test_products.py` se excluyó por la incompatibilidad previa de Torch/torchvision; no se cambiaron las dependencias históricas.
- TypeScript/Vite aprobó, con el aviso existente de tamaño del paquete principal. Docker Compose no se ejecutó: Docker no está disponible en el equipo.
- **41 pruebas Playwright aprobadas:** 35 de escritorio (29 históricas, 2 de M2, 2 de M5 y 2 de M1), más 6 de M1 en móvil, tableta y escritorio compacto. Se verificó la estimación real, abstención, artefacto ausente y accesibilidad. La inferencia histórica de imágenes sí se ejercitó por navegador.
