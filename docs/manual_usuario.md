# Manual de usuario – CommerceAI

> Plantilla. Una sección por pantalla, con capturas y ejemplo de uso.

## 1. Panel general
## 2. Tiempo estimado de entrega

En **Tiempo de entrega** (`/retrasos`), completa precio, flete, peso, cantidad, origen y destino.
Con fecha de compra se muestra la duración y una fecha estimada; sin fecha, elige mes y día de la
semana y se muestra solo la duración. No es una promesa de entrega ni una probabilidad de retraso.

## 3. Demanda de pedidos

**Para qué sirve:** anticipar cuántos pedidos entrarán cada día de las próximas semanas, para dimensionar el almacén,
el personal de preparación y la contratación de transporte.

**Dónde:** menú lateral → **Pronóstico de demanda** (ruta `/demanda`).

![Pantalla de pronóstico de demanda](evidencia_demanda/inicio-escritorio.png)

### Cómo se usa

1. Mueve el **deslizador de horizonte** para elegir cuántos días quieres pronosticar, entre 7 y 90.
2. Elige el **nivel de la banda**: 80 % para planificar el caso habitual, 95 % si prefieres cubrirte más.
3. Pulsa **Aplicar horizonte**. Nada se recalcula mientras arrastras el deslizador: la consulta se lanza al aplicar.

### Cómo leer el resultado

- **Pedidos previstos:** la suma de las estimaciones puntuales del horizonte completo. No tiene una banda agregada.
- **Promedio diario previsto:** la misma cifra repartida por día.
- **Error típico del modelo:** cuánto se equivoca el modelo, en pedidos por día, medido sobre días que **no** usó para
  entrenar. También dice si mejora o no a la regla simple de repetir la última semana.
- **El gráfico:** la línea gris continua es el histórico real; la discontinua azul, el pronóstico; la franja azul
  alrededor es la banda de incertidumbre. **Ver datos del gráfico en tabla** abre los mismos valores en una tabla con
  el mínimo y el máximo previstos de cada día.

![Banda de incertidumbre y tabla](evidencia_demanda/banda-y-tabla-escritorio.png)

### Qué significa la banda

El 80 % es el nivel nominal de la banda diaria. En la evaluación de la versión activa, 23 de 28 días quedaron dentro
de ella. Esa cobertura observada no se atribuye al nivel del 95 %, no se garantiza en otras fechas y no se puede
trasladar a la suma del horizonte.

### El pronóstico no empieza hoy

Olist es un **archivo histórico cerrado**: la última fecha con cobertura utilizable es el 18 de agosto de 2018.
Por eso el pronóstico arranca el 19 de agosto de 2018; las compras aisladas posteriores no representan demanda reciente.

### Avisos

| Lo que ves | Qué significa | Qué hacer |
|---|---|---|
| **"Estimación orientativa · Sin modelo entrenado, se repite la última semana"** | Falta el modelo en el servidor, pero el histórico es real | Avisa al administrador (manual de instalación, §4) |
| **"Datos sintéticos · solo demostración"** | Ni modelo ni datos de Olist: la serie es inventada | No tomar ninguna decisión con esos números |
| **"Procedencia no confirmada"** | No se pudo consultar el estado del sistema | Reintenta; si persiste, avisa al administrador |

![Vista en el móvil](evidencia_demanda/inicio-movil.png)

### Límites que conviene conocer

- El horizonte llega a 90 días. Más allá no se ofrece porque el histórico no cubre dos años completos y no hay
  estacionalidad anual que aprender.
- Los picos comerciales irrepetibles no se pronostican. En el histórico, el Black Friday de 2017 multiplicó por casi
  ocho la demanda de un día normal, y eso ocurrió **una sola vez**: el modelo sabe qué día cae, pero no cuánto subirá.
- El detalle completo de cómo se midió todo esto está en `docs/evaluacion_demanda.md`.

## 4. Clasificación de imágenes

La aplicación tiene dos clasificadores de fotos. El actual es **Catalogación inteligente**, de SmartRetail Perú, para
frutas y verduras (§4.1). El histórico es **Clasificación visual**, de CommerceAI, para prendas (§4.2).

### 4.1 Catalogación inteligente (productos frescos)

**Para qué sirve:** sugerir la categoría de una fruta o verdura a partir de una foto. Sirve, por ejemplo, para
registrar productos a granel en una bodega o minimarket sin buscar la categoría en una lista. Tú decides siempre si
aceptas, corriges o rechazas la sugerencia.

**Dónde:** menú lateral → **Catalogación inteligente** (ruta `/smartretail/catalogacion`).

![Pantalla de catalogación](evidencia_catalogacion_frescos/inicio-escritorio.png)

#### Cómo se usa

1. Pulsa **Elegir archivo** y selecciona una foto JPEG o PNG (hasta 5 MiB y 20 megapíxeles). Después pulsa
   **Clasificar fotografía**.
2. También puedes pulsar una de las **fotos de ejemplo** (manzana, naranja, pera, pimiento, papa o tomate). En ese caso
   la clasificación empieza sola.
3. A la izquierda verás la foto y, a la derecha, el resultado.

![Resultado con una foto de ejemplo](evidencia_catalogacion_frescos/resultado-ejemplo-escritorio.png)

#### Cómo leer el resultado

- **Categoría sugerida:** la categoría más probable según el modelo.
- **Alternativas · puntuaciones sin calibrar:** las tres categorías con mayor puntuación. La puntuación ordena las
  opciones, pero **no es una probabilidad de acierto**. Si dos están cerca, el modelo duda entre ellas.
- **Elegir otra categoría:** si la sugerencia es incorrecta, elige la correcta en la lista.
- **Rechazar resultado:** descarta la sugerencia.

La corrección y el rechazo solo afectan a la pantalla: no se guardan ni cambian el modelo.

El modelo reconoce **8 categorías**: manzana, melón, naranja, pera, mandarina tipo satsuma, pimiento morrón, papa y
tomate. Acierta aproximadamente el **87 %** de las fotos de prueba. Donde más se equivoca es entre **naranja y
mandarina**, y entre **pera y manzana**. Puedes ver el detalle por categoría y la matriz de confusión en el botón
**Detalles y evaluación del modelo**.

![Detalles y evaluación del modelo](evidencia_catalogacion_frescos/evaluacion-escritorio.png)

#### Avisos y errores

| Lo que ves | Qué significa | Qué hacer |
|---|---|---|
| Aviso amarillo **"Revisión manual"**, sin categoría sugerida | La puntuación más alta no llega al umbral: el modelo no está seguro | Revisa las alternativas o elige la categoría a mano |
| **"La imagen no se pudo leer o está corrupta."** o **"Solo se admiten archivos JPEG y PNG reales."** | El archivo no es una foto válida | Vuelve a exportar la foto en JPG o PNG |
| **"La imagen excede 5 MiB."** o **"La imagen excede 20 megapíxeles."** | La foto es demasiado grande | Reduce su tamaño o resolución |
| **"El modelo de frescos no está instalado."** (sin formulario) | El servidor no tiene el modelo entrenado | Avisa al administrador (manual de instalación, §4) |

![Revisión manual con un producto que no está en el catálogo](evidencia_catalogacion_frescos/revision-manual-escritorio.png)

#### Consejos y límites

- Fotografía **un solo tipo de producto**, que se vea bien y llene buena parte de la foto.
- **Cualquier foto recibe alguna de las 8 categorías**, aunque muestre otro producto. El aviso de revisión manual
  ayuda en algunos casos (como la palta de la captura), pero la mayoría de productos desconocidos **no** lo activan.
  Si el producto no es de las 8 categorías, ignora la sugerencia.
- El modelo se entrenó con fotos de supermercados de Suecia. **No se ha comprobado con fotos de comercios peruanos**.
- No identifica variedad, madurez, calidad, precio ni peso.

En el móvil, el resultado aparece debajo de la foto.

![Vista en el móvil](evidencia_catalogacion_frescos/resultado-ejemplo-movil.png)

### 4.2 Clasificación visual de prendas (CommerceAI, versión histórica)

**Para qué sirve:** proponer la categoría de una prenda o accesorio a partir de su foto, por ejemplo al dar de alta un
producto en el catálogo o para revisar productos mal categorizados.

**Dónde:** menú lateral → **Clasificación visual** (ruta `/productos`).

![Pantalla de clasificación visual](evidencia_clasificacion_productos/inicio-escritorio.png)

#### Cómo se usa

1. Pulsa **Elegir archivo** y selecciona una foto (JPG, PNG o WebP, hasta 5 MB).
   También puedes pulsar uno de los **ejemplos** (camisa, pantalón, vestido, zapatilla, bolso o botín), que son fotos
   reales de producto, para probar sin tener una foto a mano.
2. La clasificación empieza sola. A la izquierda verás la imagen elegida y, a la derecha, el resultado.

![Resultado con un ejemplo](evidencia_clasificacion_productos/resultado-ejemplo-escritorio.png)

#### Cómo leer el resultado

- **Categoría propuesta:** la categoría más probable según el modelo.
- **Confianza del modelo:** probabilidad que el modelo asigna a esa categoría. Es una guía, no una garantía de acierto.
- **Categorías más probables:** las tres opciones con mayor probabilidad. Si la segunda está cerca de la primera, el
  modelo duda entre ambas.

El clasificador reconoce **10 categorías**: camiseta/top, pantalón, jersey, vestido, abrigo, sandalia, camisa, zapatilla,
bolso y botín. Consulta las [métricas ligadas al artefacto activo](clasificacion_productos_metricas.json).
Los resultados del test de Fashion-MNIST no acreditan la misma precisión en fotos de catálogo.

#### Avisos y errores

| Lo que ves | Qué significa | Qué hacer |
|---|---|---|
| Aviso amarillo **"Confianza baja: revisa la categoría"** | La confianza es inferior al 70 %: el modelo no está seguro | Comprueba la categoría a mano o prueba con otra foto |
| **"No se distingue ninguna prenda del fondo"** | La imagen es lisa o la prenda no contrasta con el fondo | Usa una foto con la prenda visible sobre un fondo liso |
| **"El archivo no es una imagen válida o está dañado"** | El archivo no se puede abrir como imagen | Vuelve a exportar la foto en JPG o PNG |
| **"La imagen supera el máximo de 5 MB"** | El archivo es demasiado grande | Reduce la resolución de la foto |
| **"Clasificación no disponible"** | El modelo todavía no está entrenado en el servidor | Avisa al administrador (ver manual de instalación, §4) |

![Aviso de baja confianza](evidencia_clasificacion_productos/baja-confianza-escritorio.png)

![Error sin prenda visible](evidencia_clasificacion_productos/error-sin-prenda-escritorio.png)

#### Consejos para obtener buenos resultados

- **Una sola prenda por foto**, completa y sin cortar.
- **Fondo liso** (pared, mesa o suelo de un solo color). No hace falta que la prenda llene la foto: la imagen se
  recorta automáticamente a la prenda.
- Evita fotos con personas, maniquíes, sombras fuertes o varias prendas.
- Objetos que no son de las 10 categorías (gorras, relojes, gafas…) siempre recibirán una de ellas: no tienen sentido.

En el móvil, el resultado aparece debajo de la imagen.

![Vista en el móvil](evidencia_clasificacion_productos/resultado-movil.png)

## 5. Segmentación de vendedores

En **Segmentación de vendedores** (`/vendedores`) compara tres perfiles obtenidos con K-Means de
1.766 vendedores de Olist con al menos cinco pedidos elegibles. Las tarjetas cuentan a todo el grupo;
el gráfico y la tabla se limitan a los 300 con mayor facturación. Una etiqueta describe el promedio
del grupo, no una evaluación individual ni una causa del desempeño.

## 6. Resumen de reseñas

**Para qué sirve:** saber qué reclaman y qué valoran los clientes sin leer miles de reseñas, por vendedor, por categoría
de producto o en toda la plataforma.

**Dónde:** menú lateral → **Resumen de reseñas** (ruta `/resenas`).

![Resumen de un vendedor](evidencia_resumen_resenas/vendedor-escritorio.png)

### Cómo se usa

1. Elige qué reseñas analizar:
   - **Por vendedor:** escribe el identificador del vendedor de Olist o elige uno de la lista desplegable (aparecen los
     30 vendedores con más reseñas comentadas, con su número de reseñas y su nota media).
   - **Por categoría:** elige una categoría de producto (ordenadas por número de reseñas).
   - **Toda la plataforma:** no hay que elegir nada. La primera consulta puede tardar unos segundos.
   - **Pegar texto:** pega reseñas propias, en español o portugués.
2. Indica cuántas frases quieres por sección en **Oraciones del resumen** (de 1 a 15).
3. Pulsa **Generar resumen**. Con **Copiar resumen** obtienes el resumen completo en texto, listo para pegar en un
   informe o un correo.

![Resumen de una categoría](evidencia_resumen_resenas/categoria-escritorio.png)

### Cómo leer el resultado

- **Resumen ejecutivo:** un párrafo en español con lo esencial: nota media, porcentaje de reclamos frente a la media de la
  plataforma, temas que más se repiten en los reclamos y lo más valorado.
- **Indicadores:** reseñas analizadas, nota media, % de reclamos (notas 1–2) y % de elogios (notas 4–5).
- **Distribución de notas:** cuántas reseñas tiene cada nota.
- **Reclamos representativos / Lo más valorado:** frases reales de los clientes, elegidas porque resumen lo que dicen
  muchos otros. Se muestran tal cual, en portugués (idioma de Olist). La etiqueta “N reseñas la repiten” indica cuántos
  clientes escribieron esa misma frase, y las etiquetas azules, sus temas.
- **Temas de los reclamos:** porcentaje de reclamos que menciona cada tema. La marca vertical negra es la media de la
  plataforma: si la barra azul la supera claramente, ese problema es más frecuente que en el resto de vendedores. Al
  pasar el cursor por una barra se ve el detalle.

**Ejemplo de uso:** si un vendedor tiene muchos reclamos de “fidelidad al anuncio” por encima de la media, conviene revisar
las fotos y descripciones de sus productos. Si destaca “pedido no recibido”, el problema está en el envío.

En el modo **Pegar texto** se obtiene un resumen con las oraciones más representativas, en su orden original, y la lista
de temas detectados.

![Resumen de un texto pegado](evidencia_resumen_resenas/texto-escritorio.png)

### Avisos y errores

| Lo que ves | Qué significa | Qué hacer |
|---|---|---|
| **"Sin reseñas para ese vendedor"** | El identificador no existe o el vendedor no tiene reseñas con comentario | Revisa el identificador o elige uno de la lista |
| Aviso **"Hay pocas reseñas con comentario"** | Menos de 10 reseñas comentadas: el resumen es orientativo | Interprétalo con cautela |
| Aviso **"Reseñas no disponibles"** o **"Categorías no disponibles"** | El servidor no tiene cargados los datos de Olist | Usa **Pegar texto** o avisa al administrador (ver `data/README.md`) |
| **"Introduce al menos 20 caracteres"** | El texto pegado es demasiado corto | Pega reseñas con oraciones completas |

En el móvil, el resultado aparece debajo del formulario.

![Vista en el móvil](evidencia_resumen_resenas/plataforma-movil.png)
