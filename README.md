# SmartRetail Perú

Herramientas de análisis comercial para pequeños comercios peruanos y asesores empresariales. La aplicación está en la raíz del repositorio; `/smartretail` redirige a `/`.

| Herramienta | Qué puedes consultar |
|---|---|
| [Estimación comercial](docs/smartretail/estimacion.md) | Referencia mensual de ventas declaradas en ENAHO para negocios comparables. |
| [Pronóstico del mercado](docs/smartretail/mercado.md) | Evolución y proyecciones de indicadores agregados de PRODUCE y BCRP. |
| [Catalogación inteligente](docs/smartretail/catalogacion.md) | Sugerencias revisables para fotografías de productos frescos. |
| [Perfiles empresariales](docs/smartretail/perfiles.md) | Grupos descriptivos de comercios minoristas en ENAHO. |
| [Asistente documental](docs/smartretail/documentos.md) | Resúmenes extractivos de texto libre y boletines oficiales. |

## Demo local

Con el entorno preparado, inicia el backend y el frontend desde la raíz en dos terminales de PowerShell:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
```

```powershell
npm.cmd --prefix frontend run dev
```

Abre [SmartRetail Perú](http://localhost:5173) o la [documentación de la API](http://localhost:8000/docs). Los artefactos operativos se cargan desde `data/smartretail/` y se preparan por separado. El estado verificado se consulta en `/api/smartretail/v1/estado`.

La [documentación de integración](docs/smartretail/integracion.md) incluye arquitectura, artefactos, pruebas y arranque. La [hoja de ruta](docs/smartretail_rework_plan.md) conserva el alcance y las decisiones metodológicas.

## Compatibilidad histórica

La aplicación raíz conserva `/commerceai` y las demás rutas históricas para las [regresiones de CommerceAI](docs/auditoria_final_modulos.md). La copia duplicada de `commerceai/` se puede recuperar del historial de Git.
