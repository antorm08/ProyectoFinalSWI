# Consolidación de órdenes — PERÚ COMPRAS (2022–2025)

Esta carpeta contiene un script para consolidar los **48 CSV mensuales oficiales**, manteniendo los archivos originales intactos. Se versionan el script y el manifiesto de referencia (conteos y SHA-256), no los CSV de entrada ni los consolidados.

## Uso en Windows

1. Instala Python 3.10 o superior.
2. Abre PowerShell en `commerceai_peru_consolidacion/`. Si vas a regenerar el consolidado, guarda primero una copia local del manifiesto de referencia: el script escribe un nuevo manifiesto en `salidas/`.
3. Ejecuta `python consolidar_peru_compras.py --descargar` para intentar descargar solo los CSV mensuales que falten desde las fichas oficiales. Si ya tienes los 48 en `datos_originales/`, ejecuta el script sin `--descargar`.
4. Si el portal bloquea descargas automáticas, descarga los CSV manualmente desde [Datos Abiertos Perú](https://www.datosabiertos.gob.pe/dataset/%C3%B3rdenes-de-compra-realizadas-trav%C3%A9s-de-los-cat%C3%A1logos-electr%C3%B3nicos-central-de-compras) y guárdalos en `datos_originales/` con nombres como `ReportePCBienes202202.csv`, `ReportePCBienes202203.csv`, etc. Ejecuta entonces `python consolidar_peru_compras.py`.
5. Los resultados se crean en `salidas/`: CSV consolidado UTF-8 (separado por punto y coma) y manifiesto JSON con filas, períodos, hash SHA-256 y fuente oficial de cada archivo.

Para generar una muestra aunque falten archivos: `python consolidar_peru_compras.py --permitir-parcial` en una copia de trabajo aparte, ya que también escribe el manifiesto. Esa salida no sirve como entrada a la evaluación peruana. Antes de reproducir la evaluación, contrasta los hashes con el [manifiesto de referencia](salidas/manifiesto_consolidacion.json).

## Controles implementados

- Verificación de año/mes a través del nombre del archivo.
- Lectura de CSV separados por `;` o `,`; tolerancia a UTF-8 y Windows-1252.
- Verificación de columnas y estructura compatibles; si difieren, el programa se detiene sin presentar una mezcla como válida.
- Conservación íntegra de filas, sin eliminar duplicados automáticamente.
- Avisos de órdenes repetidas o discrepancias en el prefijo textual de la fecha de formalización. Las 7 880 alertas de junio de 2024 son falsos positivos de formato; véase la [auditoría](../docs/auditoria_dataset_peru_compras.md#3-causa-de-mes_fecha_diferente).
- Dos columnas de procedencia por fila: `FUENTE_MES` y `FUENTE_ARCHIVO`.
- Manifiesto con archivo, número de registros, origen y SHA-256.

**Importante:** estas órdenes son compras públicas, no pedidos minoristas. No hay que usar `FECHA_ÚLTIMO_ESTADO` como si fuera la fecha de entrega ni predecir `TOTAL` usando `SUB_TOTAL` e `IGV`. Antes de entrenar, comprobar cobertura, semántica de campos y sesgos temporales.
