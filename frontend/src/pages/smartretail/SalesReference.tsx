import { useState, type FormEvent } from "react";
import { categories, numericFields, salesCatalog, salesEstimate, salesInfo, type SaleResult, type SalesProfile } from "../../api/sales";
import { ChartCard, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import { useApiAction, useApiQuery } from "../../hooks/useApi";

const labels = {
  ciiu4: "Actividad económica (CIIU)", departamento: "Departamento", lugar: "Lugar de funcionamiento",
  registro: "Registro empresarial", contabilidad: "Cómo lleva las cuentas", antiguedad_meses: "Antigüedad (meses)",
  personas_ocupadas: "Personas ocupadas (incluida la persona titular)", meses_operados_12m: "Meses de operación en los últimos 12",
};
const bounds = { antiguedad_meses: [0, 1187], personas_ocupadas: [1, 98], meses_operados_12m: [0, 12] };
const pen = new Intl.NumberFormat("es-PE", { style: "currency", currency: "PEN", maximumFractionDigits: 2 });
const number = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 2 });
const failures = {
  artefacto_ausente: "El artefacto de estimación no está instalado.",
  artefacto_incompatible: "El artefacto no supera la comprobación de integridad o compatibilidad.",
  modelo_no_aprobado: "Ningún modelo fue aprobado. No se ofrecen estimaciones.",
};
const segments = { comun: "Perfiles con soporte", ponderado: "Con ponderadores de encuesta", cola: "Cola superior con soporte", todos: "Toda la cohorte (diagnóstico)" } as const;

export default function SalesReference() {
  const catalog = useApiQuery(salesCatalog);
  const model = useApiQuery(salesInfo);
  const action = useApiAction<SaleResult>();
  const [fields, setFields] = useState<Record<string, string>>({});
  const [scope, setScope] = useState<keyof typeof segments>("comun");
  const setField = (name: string, value: string) => { setFields(old => ({ ...old, [name]: value })); action.reset(); };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if ([...categories, ...numericFields].some(k => !fields[k])) return;
    const profile = Object.fromEntries([...categories.map(k => [k, fields[k]]),
      ...numericFields.map(k => [k, Number(fields[k])])]) as SalesProfile;
    void action.run(signal => salesEstimate(profile, signal));
  };
  const expectedCatalog = catalog.data?.estado === "disponible" ? catalog.data : null;
  const modelData = model.data;
  const result = action.data;

  return <div className="space-y-4">
    <PageHeader eyebrow="SmartRetail Perú · Referencia transversal" title="Referencia de ventas minoristas"
      subtitle="Compara tu perfil con las ventas del mes anterior que declararon actividades similares en ENAHO. No pronostica tus ventas."
      actions={<StatusBadge tone="info">INEI · ENAHO</StatusBadge>} />
    <Notice title="Qué significa la cifra" tone="warning">
      Es una referencia de ventas declaradas en soles. No estima ganancias, no garantiza ingresos y no debe usarse para evaluar crédito.
    </Notice>
    {catalog.loading && <LoadingState label="Verificando el catálogo ENAHO…" />}
    <ErrorBox onRetry={catalog.retry}>{catalog.error}</ErrorBox>
    {catalog.data && catalog.data.estado !== "disponible" && <ErrorBox onRetry={catalog.retry}>{failures[catalog.data.estado]}</ErrorBox>}
    {expectedCatalog && <form className="card space-y-4" onSubmit={submit}>
      <p className="text-sm text-slate-600">Todos los campos son obligatorios. Si no conoces una respuesta, no selecciones una categoría que no corresponda.</p>
      <div className="grid gap-3 sm:grid-cols-2">
        {categories.map(k => <FormField key={k} id={`sales-${k}`} label={labels[k]}>
          <select id={`sales-${k}`} className="input min-h-11" required value={fields[k] ?? ""} onChange={e => setField(k, e.target.value)}>
            <option value="">Selecciona una opción</option>
            {expectedCatalog.campos[k].map(o => <option key={o.valor} value={o.valor}>
              {k === "ciiu4" ? `${o.valor} · ` : ""}{o.etiqueta}
            </option>)}
          </select>
        </FormField>)}
        {numericFields.map(k => <FormField key={k} id={`sales-${k}`} label={labels[k]}
          hint={`Rango con soporte: ${expectedCatalog.rangos[k].join("–")}.`}>
          <input type="number" id={`sales-${k}`} className="input min-h-11" required min={bounds[k][0]} max={bounds[k][1]}
            step={1} value={fields[k] ?? ""} onChange={e => setField(k, e.target.value)} />
        </FormField>)}
      </div>
      <button className="btn-primary min-h-11" type="submit" disabled={action.loading}>Estimar referencia</button>
    </form>}
    {action.loading && <LoadingState label="Consultando la referencia ENAHO…" />}
    <ErrorBox>{action.error}</ErrorBox>
    {result && <div aria-live="polite">
      {result.estado === "sin_soporte" ? <Notice title="Perfil sin soporte suficiente" tone="warning">
        <p>No se devuelve una cifra para este perfil.</p>
        <ul className="list-disc pl-5">{result.evidencia_soporte.motivos.map(m => <li key={m}>{m}</li>)}</ul>
      </Notice> : <div className="grid gap-3 sm:grid-cols-2">
        <MetricCard label="Referencia de ventas declaradas" value={pen.format(result.referencia_pen!)}
          detail={`${result.meta.fuente} · ${result.cohorte} · ${modelData?.etiquetas[result.metodo] ?? result.metodo}`} />
        <MetricCard label="Soporte del grupo y lugar" value={result.evidencia_soporte.tramo_antecedentes?.replaceAll("_", " ")}
          detail={`Antecedentes agregados; mínimo ${result.evidencia_soporte.umbral_cruce}, no un intervalo predictivo.`} />
      </div>}
    </div>}
    <ChartCard title="Modelo y comparación con baselines" description="Ajuste ENAHO 2024. ENAHO 2025 se exploró antes de esta fase: es una comparación retrospectiva, no una prueba independiente.">
      {model.loading && <LoadingState label="Cargando métricas…" />}
      <ErrorBox onRetry={model.retry}>{model.error}</ErrorBox>
      {modelData && <>
        <ul className="mb-4 list-disc pl-5 text-sm text-slate-700">{modelData.advertencias.map(m => <li key={m}>{m}</li>)}</ul>
        {modelData.soporte_2025 && <p className="mb-3 text-sm">
          <strong>Modelo:</strong> {modelData.modelo ? modelData.etiquetas[modelData.modelo] : "No aprobado"}.
          {" "}{modelData.soporte_2025.dentro} de {modelData.soporte_2025.total} observaciones retrospectivas dentro del soporte.
        </p>}
        {Object.keys(modelData.retrospectiva_2025).length > 0 && <>
          <div className="mb-3 max-w-sm"><FormField id="sales-scope" label="Comparación retrospectiva 2025">
            <select id="sales-scope" className="input min-h-11" value={scope} onChange={e => setScope(e.target.value as keyof typeof segments)}>
              {Object.entries(segments).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
            </select>
          </FormField></div>
          <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Métricas del modelo y baselines">
            <table className="data-table">
              <caption className="pb-2 text-left text-sm">Errores en PEN. Sesgo = estimado − observado.</caption>
              <thead><tr>{["Método", "N", "MAE", "RMSE", "Mediana error abs.", "R²", "Sesgo"].map(t => <th key={t} scope="col">{t}</th>)}</tr></thead>
              <tbody>{Object.entries(modelData.retrospectiva_2025).filter(([key]) => key in modelData.etiquetas)
                .map(([key, m]) => m[scope] && <tr key={key}>
                  <th scope="row" className="p-3 text-left">{modelData.etiquetas[key]}{key === modelData.modelo && " · Seleccionado"}</th>
                  {[m[scope].n, m[scope].mae, m[scope].rmse, m[scope].medae, m[scope].r2, m[scope].sesgo]
                    .map((v, i) => <td key={i}>{v === null ? "—" : number.format(v)}</td>)}
                </tr>)}</tbody>
            </table>
          </div>
        </>}
      </>}
    </ChartCard>
  </div>;
}
