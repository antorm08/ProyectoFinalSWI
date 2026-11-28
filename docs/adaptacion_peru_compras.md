# CommerceAI Perú: evaluación de SARIMAX y K-Means

Rama: `feature/adaptacion-peru-compras`. Fuente: [auditoría de PERÚ COMPRAS](auditoria_dataset_peru_compras.md). Se usan órdenes formalizadas en los Catálogos Electrónicos de Acuerdos Marco; los resultados no representan toda la contratación pública ni la demanda insatisfecha.

**Decisión:** se entrenaron y evaluaron ambos módulos, pero **ninguno se integró al frontend ni al backend**. SARIMAX no superó al ingenuo estacional en MAE de 2025. K-Means es útil para describir dos perfiles anuales agregados, pero no para asignar a cada proveedor un segmento que se presuma estable entre años. La aplicación y sus artefactos internacionales quedan intactos.

## Capa de datos

[`ml/peru/data.py`](../ml/peru/data.py) lee el consolidado en solo lectura, valida su SHA-256 contra el manifiesto y comprueba unicidad de órdenes, cobertura, conteos y archivo de procedencia de cada mes. Lee los RUC como identificadores, interpreta las tres fechas en ISO o en día/mes/año explícito y verifica el mes de formalización y la cronología. Las **7 880 filas de junio de 2024** se conservan. Convierte importes a céntimos enteros y valida `SUB_TOTAL + IGV = TOTAL`. Conserva **448 009 órdenes**, **48 lotes** y **759 341 840 943 céntimos** de `TOTAL` registrado.

La salida conserva la referencia de orden, mes y archivo; fecha de formalización, generación y último estado; RUC de proveedor y entidad; procedimiento, estado, tres importes y etiqueta literal de acuerdo. Añade código cuando está presente y **33 familias descriptivas** al retirar ese prefijo y normalizar espacios. No se imputa un acuerdo faltante ni se afirma una taxonomía oficial. Los CSV originales y el consolidado quedan intactos.

## SARIMAX: órdenes formalizadas

**Variable objetivo:** conteo de órdenes distintas por `formalizacion`, todos los estados. No son pedidos iniciados, líneas de producto ni demanda no atendida. Enero recurrentemente bajo y cambio en fines de semana desde 2024 motivan verificar la frecuencia en vez de reciclar la serie diaria de Olist.

- **Mensual:** 48 meses; objetivo de un mes calendario completo por origen. **Semanal:** semanas completas de lunes a domingo; cuatro por origen, desde el primer lunes del mes objetivo. Se excluyen semanas parciales al borde del dataset. La serie diaria es un diagnóstico con **322 días sin registro conservados como `NA`**, no se entrena como diaria. Los agregados cuentan solo órdenes registradas y un período completamente sin registros quedaría desconocido. No se imputan pedidos ni se da por hecho que los días sin fila sean ceros de demanda.
- **Origen temporal:** primer día del mes a las 00:00, 12 orígenes de desarrollo en **2024** y 12 de prueba final en **2025**. Historia expansiva desde 2022. Un lote se considera disponible solo después de su `FECHA_PROCESO` máxima más **7 días**; se usa el último prefijo mensual continuo y, en semanal, solo semanas completas incluidas en ese prefijo. El modelo pronostica también los pasos intermedios no observados, pero solo se puntúa el horizonte objetivo. Este retardo es un supuesto, **no** fecha de publicación. Se repite la prueba con **30 días** como sensibilidad, sin volver a seleccionar el modelo.
- **Candidatos:** SARIMAX de baja dimensión sobre `log1p(conteo)`; AR(1), nivel local con MA(1) diferenciado, variantes con calendario y una opción estacional mensual de período 12. Las exógenas son calculables de antemano: enero, febrero y días lunes a viernes en mensual; fracciones semanales de enero/febrero y dos términos armónicos anuales en semanal. No se usan Black Friday, feriados brasileños, estados ni importes. El pronóstico invierte `log1p` y se trunca en cero; se evalúa ese valor central en conteos, no se asegura que sea la media esperada en la escala original.
- **Baselines:** último período disponible, media de tres meses/cuatro semanas, repetir el período equivalente de un año atrás (52 semanas en semanal), y media estacional de hasta tres años previos disponibles. Selección por MAE de desarrollo con ajustes completos y convergentes. Se congelan especificación y baseline antes de evaluar 2025; los parámetros se reajustan por origen con los lotes ya disponibles en ese corte.
- **Evaluación:** MAE, RMSE, sesgo, WAPE y cobertura/ancho de intervalo paramétrico central del 80 %, sin calibración externa. No comparar directamente errores absolutos de un mes y una semana; mirar mejora relativa contra sus líneas base. Se exige convergencia en los 12 orígenes de desarrollo y prueba y en el reajuste final, MAE de prueba al menos 5 % menor al baseline fijado, no quedar detrás de otro baseline, ganar al menos 7 de 12 orígenes y cobertura empírica ≥60 % para considerar integración retrospectiva. Los umbrales son criterios del piloto y no certificación estadística u operativa.

### Resultados SARIMAX

La serie mensual incluye **48 períodos y 448 009 órdenes**. La semanal tiene **208 semanas completas y 447 820 órdenes**: quedan fuera **189 órdenes** de los bordes parciales, no se borran de la capa de datos. No hay semanas completas sin registros. Se evalúan 12 meses y 48 semanas de 2025, respectivamente.

| Candidato o baseline | MAE mensual 2024 | MAE mensual 2025 | MAE semanal 2024 | MAE semanal 2025 |
|---|---:|---:|---:|---:|
| Último período disponible | 4 091,67 | 3 355,42 | 1 093,54 | 771,60 |
| Promedio reciente | 3 978,11 | 2 808,03 | 1 072,82 | 801,89 |
| **Ingenuo estacional** | **1 758,50** | **1 506,08** | **404,77** | **445,58** |
| Promedio estacional | 2 353,17 | 2 321,36 | 584,14 | 597,66 |
| **SARIMAX seleccionado en 2024** | **1 805,42** | **1 572,50** | **508,92** | **459,36** |

- **Mensual:** SARIMAX `(1,0,0)×(1,0,0)[12]`; MAE **4,41 % mayor** que el ingenuo estacional y **6/12** orígenes ganados. WAPE **20,71 %** vs. **19,84 %**, RMSE **2 019,97** vs. **2 023,02** y sesgo **+823,51** órdenes/mes. La banda del 80 % cubrió **9/12** meses; ancho medio **4 451** órdenes. Con demora de 30 días, MAE **1 504,20** vs. **1 506,08**: diferencia demasiado pequeña para justificar el modelo.
- **Semanal:** SARIMAX `(1,0,0)` con exógenas de calendario; MAE **3,09 % mayor** y **4/12** orígenes ganados. WAPE **26,18 %** vs. **25,39 %**, RMSE **574,15** vs. **630,78** y sesgo **+405,45** órdenes/semana. La banda del 80 % cubrió **40/48** semanas; ancho medio **2 139** órdenes. Con 30 días, MAE **467,91** vs. **445,58**.
- El AR(1) mensual con calendario tuvo MAE **1 478,63** en desarrollo, pero solo convergió en **10/12** orígenes. No se eligió ni se probó sobre 2025. Los JSON registran también candidatos descartados y avisos; la mejora de RMSE de los finalistas no compensa que perdieron en la métrica primaria predefinida.

**Próximo paso:** conservar el ingenuo estacional como referencia offline. Incorporar 2026 y sellos reales de disponibilidad como nuevos datos de prueba; evaluar cambios de nivel y de calendario local sin volver a usar 2025 para certificar un modelo elegido a partir de él.

## K-Means: perfiles de actividad de proveedores

Cada observación es un **RUC–año calendario**, con al menos **cinco órdenes** formalizadas en esa ventana. Variables: número de órdenes, suma de `TOTAL` registrado en soles, RUC de entidades distintas, familias distintas y meses activos (1–12). El RUC es clave, no variable de aprendizaje. Se usan `log1p` y `StandardScaler`; el espacio de distancia se ajusta solo con 2024. No se usan estados como predictores, ingresos cobrados, retrasos ni notas.

- **Desarrollo (2024):** `k=2…8`, `n_init=20`, semilla 42. Silhouette exacto en el espacio transformado, tamaños, inercia media por RUC, tres nuevas semillas y 20 réplicas de bootstrap por RUC. Cada réplica vuelve a ajustar todo el pipeline y se compara por ARI con la partición de referencia sobre los mismos proveedores de 2024. Se elige por Silhouette entre candidatos con Silhouette ≥0,25, grupo mínimo ≥5 % y percentil 10 del ARI de bootstrap ≥0,75. Las asignaciones de RUC comunes en 2023 frente a 2024 sirven de contraste, no se usan para ajustar.
- **Prueba (2025):** se aplican escalas y centroides de 2024 sin cambiar `k`. Se comprueba separación, tamaños, concordancia con un reajuste diagnóstico independiente en 2025 y estabilidad del mismo RUC elegible en ambos años. Requisitos de integración operativa: mantener Silhouette ≥0,25, tamaño mínimo ≥5 %, ARI de reajuste ≥0,70 y ARI temporal ≥0,50. ARI corrige el acuerdo por azar y no depende de los números de grupo. Cambiar de grupo puede reflejar comportamiento o composición real, no incumplimiento ni error de etiquetado.
- **Sensibilidad:** en 2024 se contrasta quitar monto, cambiar el mínimo a dos/diez órdenes y excluir `RESUELTA` y `ORDEN DE COMPRA NULA`. Los perfiles se explican con medianas, cuartiles y volúmenes agregados, no con nombres de desempeño. `TOTAL` no es facturación cobrada y proveedores de baja actividad quedan fuera de la segmentación.

### Resultados K-Means

| k | Silhouette 2024 | Grupo más pequeño | ARI bootstrap p10 | Elegible en desarrollo |
|---:|---:|---:|---:|:---:|
| **2** | **0,360** | 47,9 % | **0,950** | Sí |
| 3 | 0,267 | 29,1 % | 0,853 | Sí |
| 4 | 0,263 | 15,0 % | 0,799 | Sí |
| 5 | 0,264 | 12,0 % | 0,798 | Sí |
| 6 | 0,260 | 9,5 % | 0,518 | No |
| 7 | 0,237 | 9,1 % | 0,613 | No |
| 8 | 0,249 | 8,4 % | 0,577 | No |

Se incluyeron **1 655 de 2 317 RUC** en 2024 (101 497 órdenes) y **1 312 de 1 693 RUC** en 2025 (90 310 órdenes). Estas son las medianas de perfiles con el mismo modelo de 2024:

| Año | Perfil | RUC | Órdenes | Monto anual (S/) | Entidades | Familias | Meses activos |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024 | Mayor volumen observado | 862 | 66 | 742 365,95 | 40 | 2 | 10 |
| 2024 | Menor volumen observado | 793 | 12 | 104 742,93 | 9 | 1 | 5 |
| 2025 | Mayor volumen observado | 716 | 69 | 836 807,15 | 43 | 2 | 10 |
| 2025 | Menor volumen observado | 596 | 13 | 135 331,77 | 9 | 1 | 6 |

- **Forma de los grupos:** Silhouette **0,362** en 2025 y ARI **0,817** frente a un reajuste diagnóstico de ese mismo año. En 2024, ARI mínimo **1,000** entre reinicios comparados y mediana bootstrap **0,983**. Estos resultados respaldan el uso descriptivo agregado.
- **Estabilidad temporal individual:** de los **1 115 RUC** elegibles en ambos años, **334 (30,0 %)** cambiaron de grupo. ARI **0,157** frente al mínimo **0,50**; la comparación 2023–2024 ya indicaba ARI **0,101**. Además, **540 RUC** elegibles en 2024 no son elegibles en 2025 y **197** aparecen solo en la cohorte elegible de 2025.
- **Sensibilidad:** quitar monto produce ARI **0,849** y excluir órdenes resueltas/nulas, **1,000**. Mover la elegibilidad de cinco a **dos** o **diez** órdenes cambia más la partición entre RUC comunes (ARI **0,409** y **0,478**, respectivamente). No interpretar los segmentos como atributos duraderos del proveedor ni utilizar el umbral de actividad para vetarlo o evaluarlo.

**Próximo paso:** usar perfiles anuales agregados como análisis offline, no como etiqueta operativa. Antes de presentar segmentación a usuarios, probar ventanas comparables y reglas de elegibilidad justificadas por el caso de uso; validar en otro período y distinguir cambios reales de actividad, cambios de cobertura y efectos de la taxonomía descriptiva.

## Reproducción y archivos

Preparar el CSV completo local con la [guía de consolidación](../commerceai_peru_consolidacion/LEEME.md) y verificarlo contra el manifiesto de referencia. Usar un entorno con Pandas, NumPy, scikit-learn, statsmodels, joblib y threadpoolctl (esta última dependencia de scikit-learn). La corrida se realizó con Python **3.12.10**, Pandas **3.1.1**, NumPy **2.5.5**, scikit-learn **1.9.1** y statsmodels **0.15.0**, desde el entorno `backend/.venv` ya existente. Desde la raíz, con ese intérprete activo:

```powershell
python -m ml.peru.data --run peru_2022_2025_v2
python -m ml.peru.demand --run peru_2022_2025_v2
python -m ml.peru.sellers --run peru_2022_2025_v2
$env:COMMERCEAI_PERU_RUN = "peru_2022_2025_v2"
python -m unittest ml.tests.test_peru -v
```

Usar otro identificador para repetir sin sobrescribir. Las corridas se guardan en `data/peru_compras/<run>/`, excluido de Git. No copiar binarios experimentales al directorio de modelos activos.

| Salida local | Contenido |
|---|---|
| `ordenes.csv.gz`, `lotes_mensuales.csv`, `datos.json` | Órdenes derivadas, disponibilidad aproximable y manifiesto con validaciones y SHA-256. |
| `sarimax/diaria_cobertura.csv`, `sarimax/serie_{mensual,semanal}.csv` | Cobertura diaria y conteos por frecuencia. |
| `sarimax/backtest_{mensual,semanal}.csv`, `sarimax/metricas.json` | Predicción por origen, corte, real, intervalo, métricas completas, avisos y decisión. |
| `sarimax/candidato_{mensual,semanal}.pkl` | Ajustes experimentales con todo 2022–2025 después de la evaluación; recarga comprobada. No constituyen una prueba adicional. |
| `kmeans/candidato_2024.joblib`, `kmeans/asignaciones_locales.csv.gz`, `kmeans/metricas.json` | Pipeline 2024, asignaciones locales por RUC de 2024/2025 y evidencia de estabilidad, perfiles y coberturas. No publicar el detalle por RUC automáticamente. |

**Pruebas:** 9/9 en [`ml/tests/test_peru.py`](../ml/tests/test_peru.py) con datos reales y artefactos finales: fechas y céntimos, rutas de corrida, ventanas, conteos de la fuente, días sin registros, corte cronológico, huellas y agregación independiente por año. Cada entrenamiento comprueba la equivalencia de predicciones al recargar el artefacto. Se recalcularon los SHA-256 de los 48 originales y del consolidado: coinciden con el manifiesto original. También pasaron 32 pruebas existentes de demanda Olist y 4 de vendedores Olist; estas últimas emitieron avisos de versión al leer los artefactos existentes desde el intérprete global con scikit-learn 1.9.0.

## Módulos sin adaptación en esta fase

- **Gradient Boosting / ETA:** sigue usando Olist (Brasil); no se dispone de recepción efectiva peruana en este CSV.
- **CNN:** sigue usando Fashion-MNIST; faltan imágenes peruanas etiquetadas por ficha/SKU.
- **TextRank:** su modo de reseñas sigue usando Olist; el modo manual de texto no cambia. Los PDF peruanos no se incorporaron en esta fase.
