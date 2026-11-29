# M4 · Perfilamiento descriptivo de negocios minoristas

**M4 explora patrones operativos y de gestión en ENAHO.** La unidad es una persona en su actividad principal, no un negocio censado. Las etiquetas resumen los grupos de la muestra: no son tipos naturales, calificaciones, riesgo, evidencia causal ni pronósticos de supervivencia. No hay asignación individual ni uso crediticio o sancionador.

## Población y fuentes

Se verificaron los **seis SHA-256** de INEI del [manifiesto](sources.json): módulos 77 (independientes), 500 (empleo) y diccionarios de 2024 y 2025. Se reutiliza [`enaho.prepare`](../../ml/smartretail/enaho.py) con `require_sales=False`. El lector Stata conserva ceros iniciales, exige tipos y esquema, detecta duplicados y une actividad principal con empleo por clave textual y cardinalidad 1:1. Se aplica `activida="1"`, `p507∈{1,2}`, `e13b=2` y clase válida CIIU Rev. 4 de la **división 47**.

| Etapa | ENAHO 2024 | ENAHO 2025 |
|---|---:|---:|
| Filas del módulo 77 | 19.637 | 18.737 |
| Filas del módulo 500 | 85.992 | 84.853 |
| Actividades principales / cruce faltante | 15.226 / 0 | 14.747 / 0 |
| Empleadores o independientes | 15.226 | 14.747 |
| Compra y venta de mercaderías | 5.540 | 5.387 |
| Comercio minorista, división 47 | 4.890 | 4.734 |
| Predictores operativos válidos | 4.890 | 4.734 |
| Observaciones excluidas por hogar coincidente | — | 1.314 |
| **Cohorte final** | **4.890** | **3.420** |

Se contrastan hogares 2025 con todo el módulo de empleo 2024, por numeración anual o conglomerado del marco cuando es válido, más vivienda y hogar. Es una exclusión conservadora, no un enlace longitudinal probado. Las claves se usan únicamente offline para cruces y remuestreo. No se exige `e17t`, departamento válido ni el soporte de M1; en estos snapshots los campos operativos no eliminaron filas y las ventas válidas coincidieron con los conteos minoristas antes de excluir hogares. Un valor monetario faltante o centinela seguiría presente como `null` descriptivo, sin afectar la inclusión.

## Variables y distancia

Diccionarios de 2024 pp. 467–470 y de 2025 pp. 361–364 (páginas físicas): `e6a/e6b` antigüedad en años/meses, `e8a` total de personas (incluida la titular), `e9a` meses que funcionó en los últimos 12; `e1` registro, `e1b` prácticas contables y `e2` lugar. Antigüedad se expresa en meses. Meses operados se trata como conteo ordenado de 0 a 12, no como categorías nominales. `e3` (tenencia) y `e4a5` (internet) se excluyen: se observaron **1.614/1.514** saltos por lugar en minoristas, sin respuestas incompatibles en ese tramo. No se imputa «no» por un salto. CIIU (grupo de tres dígitos), departamento y ventas del mes previo solo describen los perfiles; no intervienen en la distancia, junto con compras, utilidad, ponderadores e identificadores. Se rechazan observaciones con campos operativos inválidos, no se inventan categorías negativas.

El ajuste base recorta el espacio de agrupamiento a P1–P99 **del entrenamiento** y aplica `log1p` a antigüedad y personas; meses operados se conserva en escala lineal. Cada número se normaliza al rango recortado. El resumen final conserva medianas originales sin recortar. Cada nominal se codifica en un bloque one-hot dividido por √2: antes de balancear familias, un desacuerdo aporta una unidad al cuadrado de la distancia, sin importar cuántas columnas se crearon. Niveles con menos de 20 observaciones de ajuste y niveles nuevos se agrupan en «otros» para la distancia, no se imputan como otro código oficial.

Los límites de transformación fueron **1–480 meses** de antigüedad, **1–4 personas** y **1–12 meses operados**. El recorte de antigüedad afectó 44 observaciones en 2024 y 38 en 2025; el de personas, 26 en 2024. No se publican conteos menores de 20 para estos diagnósticos. Ninguna de esas observaciones se eliminó por estar fuera del rango de transformación.

La distancia es euclidiana sobre esos bloques. Para igualar la **contribución esperada a la distancia cuadrática** de familias numérica y categórica en 2024, cada familia se multiplica por `√(peso / suma de varianzas de sus columnas)`. La identidad `E||X−X′||²=2ΣVar(X_j)` justifica el balance, no implica importancia empresarial idéntica para cada variable. Se entrenan niveles, límites y escalas de nuevo en cada réplica; para 2025 se congelan los de 2024. `factora07` no entra al ajuste; se usa únicamente para contrastar proporciones descriptivas dentro de la muestra y no reconstruye el diseño complejo ni estima el total de negocios del Perú.

## Protocolo y evaluación

[Protocolo v1](profiles_protocol.json), congelado antes de la corrida final:

- **Referencia interpretable:** registro → grupo registrado; si no, lugar fijo (códigos 6–10) frente a demás lugares.
- **K-Means:** `k=2…6`, 10 inicializaciones por ajuste y 4 semillas. **Ward:** árbol euclidiano y cortes `k=2…6`, determinista. Ward trabaja sobre todas las filas de desarrollo, no sobre una muestra separada. Gower + k-medoids se consideró como alternativa para mixtas; se dejó fuera en esta fase para no añadir un optimizador adicional ni duplicar el cálculo cuadrático. Ward y K-Means permiten comparar los tres índices sobre la misma representación balanceada. No se comparan los índices de separación a través de espacios distintos.
- **Remuestreo:** 12 réplicas por conglomerado con reemplazo, semilla 202411. Se vuelven a ajustar preprocesamiento y agrupamiento; se evalúa ARI contra la partición base sobre las **mismas filas ancla 2024** usando centroide más cercano en cada réplica. En Ward, ese paso es una aproximación, no una extensión exacta de la jerarquía; se exige ARI ≥0,85 respecto a la partición original. 12 réplicas son un diagnóstico acotado, no intervalos inferenciales.
- **Variaciones:** log vs. lineal, recorte vs. todo el rango, peso categórico 0,5 y 2, retirada del lugar y retirada de las dos variables de gestión. Se reporta ARI entre las mismas filas 2024, no se comparan Silhouettes entre transformaciones.
- **Selección:** tamaño por grupo ≥30 y ≥5 %, Silhouette ≥0,12, ARI mediano de remuestreo/semillas ≥0,55 cuando aplica y al menos dos rasgos que distingan cada cluster (medianas con diferencias predefinidas o 15 puntos porcentuales categóricos frente al resto). La mediana ARI de los cuatro cambios de representación debe alcanzar 0,45; las exclusiones se usan para diagnóstico, no como veto. Entre candidatos a ≤0,07 del mejor ARI bootstrap, se prefiere menor `k`, mayor estabilidad y, solo después, Silhouette. Los umbrales son reglas operativas de demo, no pruebas de existencia de tipos. Si no hay configuración elegible, no se publican perfiles.

### Comparación 2024 · 4.890 observaciones

Silhouette y Calinski–Harabasz mayores y Davies–Bouldin menor sugieren mejor separación *interna* en el mismo espacio. Los tamaños siguen el orden de etiqueta del algoritmo, no el de publicación. Tiempo de ajuste observado local, un hilo; para Ward se construye una sola jerarquía y se calculan los cinco cortes.

| Método | k | Silhouette | Davies–Bouldin | Calinski–Harabasz | Tamaños | ARI bootstrap mediano | Segundos |
|---|---:|---:|---:|---:|---|---:|---:|
| Reglas | 3 | 0,123 | 2,605 | 528,69 | 763 / 2.554 / 1.573 | — | 0,001 |
| **K-Means** | **2** | **0,318** | **1,295** | **1.549,12** | **847 / 4.043** | **1,000** | **0,060** |
| K-Means | 3 | 0,229 | 1,645 | 1.463,21 | 1.683 / 2.384 / 823 | 0,998 | 0,036 |
| K-Means | 4 | 0,230 | 1,542 | 1.323,59 | 1.208 / 1.259 / 796 / 1.627 | 0,999 | 0,035 |
| K-Means | 5 | 0,241 | 1,444 | 1.230,86 | 787 / 980 / 1.518 / 890 / 715 | 0,996 | 0,051 |
| K-Means | 6 | 0,241 | 1,430 | 1.118,47 | 709 / 1.515 / 834 / 769 / 458 / 605 | 0,812 | 0,065 |
| Ward | 2 | 0,309 | 1,340 | 1.520,19 | 886 / 4.004 | 0,945 | 1,093 |
| Ward | 3 | 0,221 | 1,790 | 1.334,21 | 886 / 1.726 / 2.278 | 0,888 | 1,093 |
| Ward | 4 | 0,233 | 1,612 | 1.177,76 | 886 / 1.039 / 2.278 / 687 | 0,952 | 1,093 |
| Ward | 5 | 0,205 | 1,608 | 1.104,38 | 886 / 1.039 / 1.424 / 854 / 687 | 0,855 | 1,093 |
| Ward | 6 | 0,213 | 1,528 | 1.010,88 | 886 / 603 / 1.424 / 854 / 687 / 436 | 0,863 | 1,093 |

**K-Means k=2** pasó el protocolo; dos rasgos por perfil superaron los umbrales de caracterización y la estabilidad ganó entre las soluciones de dos grupos. En semillas, ARI 1,000; en remuestreo, mediana 1,000 y mínimo 0,997. K-Means k=3 se descartó por sensibilidad (ARI mediano 0,281 de las cuatro variantes de representación). La solución seleccionada tiene **separación parcial** (Silhouette ≈0,32), no clases naturales. Su acuerdo con las reglas es prácticamente nulo (ARI −0,016).

| Sensibilidad del seleccionado en 2024 | ARI |
|---|---:|
| Sin log | 0,968 |
| Sin recorte | 1,000 |
| Mitad del peso categórico | 0,998 |
| **Doble peso categórico** | **−0,014** |
| **Sin lugar** | **−0,014** |
| Sin registro ni contabilidad | 0,987 |

La mediana de las cuatro transformaciones fue 0,983, pero **dos decisiones razonables cambian sustancialmente la partición**. En ambos diagnósticos alternativos, los dos grupos tienen mediana de 12 meses operados y pasan a diferenciarse principalmente por llevar o no cuentas. No debe confundirse estabilidad de ajuste con robustez a la definición del problema. Se publica como exploración bajo un espacio explícito, no como procedimiento para asignar comerciantes. Si se necesita una tipología resistente a esas decisiones, se recomienda comparar ejes descriptivos continuos de antigüedad/continuidad y prácticas de gestión con audiencias usuarias antes de usar grupos discretos.

**Transferencia 2025:** se aplicaron la transformación y los centroides de 2024 sin reajustarlos; Silhouette 0,322, Davies–Bouldin 1,265 y Calinski–Harabasz 1.118,95. Comparando esa transferencia con el reajuste diagnóstico de `k=2` sobre las **mismas 3.420 filas 2025 y la representación congelada**, ARI **0,997**. La comparación de los años no mide persistencia de negocios, deriva causal ni validación independiente: 2025 ya se exploró.

### Perfiles obtenidos

Etiquetas derivadas de las medianas 2024 y mantenidas en 2025 para la comparación; no afirman que cada persona tenga ese rasgo. Ventas externas = mediana no ponderada en PEN nominales, no insumo de agrupamiento.

| Perfil | N 2024 / 2025 | % muestral | % ponderado | Antigüedad mediana (meses) | Personas / meses operados (medianas) | Registro empresarial | Ventas observadas (PEN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 · Operación todo el año, una persona típica | 4.043 / 2.829 | 82,7 / 82,7 | 81,9 / 84,5 | 60 / 60 | 1 y 12 / 1 y 12 | 17,9 / 17,6 % | 1.559 / 1.600 |
| P2 · Operación parte del año, una persona típica | 847 / 591 | 17,3 / 17,3 | 18,1 / 15,5 | 3 / 3 | 1 y 3 / 1 y 3 | 4,8 / 4,7 % | 700 / 750 |

En 2024 no llevaba cuentas el 62,3 % de P1 y el 69,9 % de P2. En ambos, el lugar modal fue habitaciones de la vivienda (29,7 % y 36,2 %), sin mayoría; la actividad permitida más frecuente fue CIIU 472. Las tablas API/UI también muestran departamentos y categorías sin cruces entre dimensiones. No se deduce que registro, antigüedad o lugar causen diferencias de ventas.

### PCA y privacidad

PCA se ajusta en 2024 sobre la representación de seis variables, ya expandida y balanceada. PC1 explica **28,9 %**, PC2 **19,6 %**, juntas **48,5 %**; 2025 usa la misma proyección. El gráfico muestra un centroide por perfil y cohorte, redondeado, **no puntos de personas**. La distancia 2D pierde más de la mitad de la varianza y los ejes no son variables originales. Los conteos por perfil tienen mínimo 30. Las celdas univariadas menores de 20 se suprimen con supresión complementaria; tampoco se publica el total registrado cuando pueda reconstruir un subtipo oculto. No hay cruces interactivos, identificadores, asignaciones o exportación de filas. Los centroides sin proyectar quedan solo en el artefacto local de modelo.

## API, archivos y ejecución

| Ruta bajo `/api/smartretail/v1/perfiles` | Contrato |
|---|---|
| `GET /cohortes` | Estado, fuente, snapshot, cohortes y advertencias. |
| `GET /modelo` | Configuraciones, métricas, sensibilidad y transferencia sin filas. |
| `GET ?cohorte=2024` (o `2025`) | Cobertura, perfiles, características, distribución y PCA agregado. `404` cohorte desconocida, `422` parámetro mal formado, `503` si falta snapshot, es incompatible o no se aprobaron perfiles. |

La pantalla **`/smartretail/perfiles`** usa estas tres rutas y reutiliza layouts y componentes de gráficos. No modifica el dashboard ni los endpoints históricos. Código: [preparación compartida](../../ml/smartretail/enaho.py), [experimento](../../ml/smartretail/profile_experiment.py), [exportación](../../ml/smartretail/profile_snapshot.py), [contrato](../../backend/app/smartretail/profiles_contract.py), [servicio](../../backend/app/services/smartretail/profiles.py), [API](../../backend/app/api/routes/smartretail/profiles.py), [cliente](../../frontend/src/api/profiles.ts) y [pantalla](../../frontend/src/pages/smartretail/Profiles.tsx).

Desde la raíz, con el entorno de backend existente:

```powershell
$fuentes = 'C:\ruta\a\originales'
$python = '.\backend\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'backend'
& $python -B -m ml.smartretail.verify_sources --root $fuentes --module M4
& $python -B -m ml.smartretail.profile_snapshot --root $fuentes --output data/smartretail/perfiles-enaho-v1
& $python -m uvicorn app.main:app --app-dir backend --port 8000
# En otra terminal:
npm.cmd --prefix frontend run dev
```

La carpeta de salida debe ser nueva; `SMARTRETAIL_PROFILES_DIR` permite servir otra ubicación. Abrir `http://localhost:5173/smartretail/perfiles`. La preparación lee temporalmente el Stata de empleo de ≈1 GB en disco; la matriz densa principal 2024 tiene ≈191 MB más las estructuras de trabajo. No se añadieron dependencias. El API verifica huellas y esquema JSON y no ajusta modelos ni dispone de microdatos. El manifiesto es una raíz de confianza local, no una firma externa. La huella de `modelo.json` fue la misma en dos corridas; `perfiles.json` incluye tiempos y no tiene por qué reproducirse byte a byte.

| Artefacto instalado | SHA-256 |
|---|---|
| `modelo.json` | `ed54db5ae7640814bd8df254f8b663727c8e8128fabc1175199905d750f8e5c8` |
| `perfiles.json` | `9a97e50c81ceb7667ef6ef56db7eabd132acb822e42402cdbfe4c774544d38dc` |

Para pruebas con Stata real, fija `$env:SMARTRETAIL_ENAHO_ROOT=$fuentes` y ejecuta `& $python -B -m unittest ml.tests.test_smartretail_profiles -v`; para navegador, con API y Vite disponibles, `npm.cmd --prefix frontend run test:e2e -- smartretail-profiles`. No usar los perfiles para contrastes causales, extrapolación nacional o asignación individual.

### Verificación

- **226 pruebas Python aprobadas**, incluidas 8 nuevas de M4 con los originales locales y regresiones de M1, M2, M5, CommerceAI y Perú Compras. `ml/tests/test_products.py` se excluyó por la incompatibilidad previa de Torch/torchvision; no se cambiaron esas dependencias.
- Se verificaron la proyección Stata, el filtro sin ventas obligatorias, la integridad y supresión del snapshot, y la reproducibilidad con la misma huella de modelo en dos corridas. Docker Compose no se probó porque Docker no está disponible en el equipo.
- La compilación TypeScript/Vite pasó con el aviso previo de tamaño del paquete principal.

**43 comprobaciones Playwright aprobadas en Edge:** 8 de M4 en `desktop` (1440×1000), `compact-desktop` (1024×900), `tablet` (768×1024) y `mobile` (375×812), más 35 de regresión solo en `desktop` (29 históricas y 6 de M1/M2/M5). M4 cruza ambas cohortes, gráficos y métricas con la API real y ejecuta axe. Para el escenario sin snapshot simula exclusivamente el estado del catálogo; nunca simula datos de una cohorte. La inferencia de imágenes histórica sí pasó en navegador.
