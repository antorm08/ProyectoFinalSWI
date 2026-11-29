import { useState, type FormEvent } from "react";
import { categories, numericFields, salesCatalog, salesEstimate, salesInfo, type SaleResult, type SalesProfile } from "../../api/sales";
import { ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import Icon from "../../components/Icon";
import EvaluationDialog from "../../components/EvaluationDialog";
import { useApiAction, useApiQuery } from "../../hooks/useApi";

const labels = {
  ciiu4: "Actividad principal", departamento: "Departamento", lugar: "Lugar de venta",
  registro: "Registro del negocio", contabilidad: "Cómo llevas las cuentas",
  antiguedad_meses: "Antigüedad en meses", personas_ocupadas: "Personas que trabajan",
  meses_operados_12m: "Meses activos en el último año",
};
const hints = {
  ciiu4: "Elige qué vendes. No necesitas saber el código CIIU.",
  lugar: "Por ejemplo: tienda, mercado o vivienda.",
  registro: "No necesitas ingresar tu número de RUC.",
  contabilidad: "Si usas un cuaderno, elige «Apuntes personales».",
  antiguedad_meses: "Por ejemplo, 2 años son 24 meses.",
  personas_ocupadas: "Incluye al titular. Si trabajas solo, escribe 1.",
  meses_operados_12m: "Si atendiste todo el año sin parar, escribe 12.",
};
const example = {
  ciiu4: "4721", departamento: "15", lugar: "10", registro: "3", contabilidad: "4",
  antiguedad_meses: "36", personas_ocupadas: "1", meses_operados_12m: "12",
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
const fieldControl = "input min-h-11 hover:border-slate-400";

export default function SalesReference() {
  const catalog = useApiQuery(salesCatalog);
  const model = useApiQuery(salesInfo);
  const action = useApiAction<SaleResult>();
  const [fields, setFields] = useState<Record<string, string>>({});
  const [scope, setScope] = useState<keyof typeof segments>("comun");
  const setField = (name: string, value: string) => { setFields(old => ({ ...old, [name]: value })); action.reset(); };
  const loadExample = () => { setFields(example); action.reset(); };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if ([...categories, ...numericFields].some(k => !fields[k])) return;
    const profile = Object.fromEntries([...categories.map(k => [k, fields[k]]),
      ...numericFields.map(k => [k, Number(fields[k])])]) as SalesProfile;
    void action.run(signal => salesEstimate(profile, signal));
  };
  const expectedCatalog = catalog.data?.estado === "disponible" ? catalog.data : null;
  const exampleAvailable = expectedCatalog && categories.every(k => expectedCatalog.campos[k].some(o => o.valor === example[k]));
  const modelData = model.data;
  const result = action.data;

  return <div className="mx-auto max-w-6xl space-y-4">
    <PageHeader eyebrow="SmartRetail Perú · Estimación comercial" title="Consulta una referencia de ventas mensuales"
      subtitle="Compara tu negocio con las ventas mensuales, en soles, que declararon comercios similares en la encuesta ENAHO del INEI. La cifra no pronostica tus ventas."
      actions={<EvaluationDialog id="sales-model" eyebrow="ENAHO · 2025">
        {model.loading && <LoadingState label="Cargando métricas…" />}
        <ErrorBox onRetry={model.retry}>{model.error}</ErrorBox>
        {modelData && <>
          {modelData.soporte_2025 && <dl className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-brand-100 bg-brand-50 p-3">
              <dt className="text-xs font-semibold text-brand-700">Modelo seleccionado</dt>
              <dd className="mt-1 font-semibold">{modelData.modelo ? modelData.etiquetas[modelData.modelo] : "No aprobado"}</dd>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
              <dt className="text-xs font-semibold text-slate-600">Casos dentro del alcance en 2025</dt>
              <dd className="mt-1 font-semibold tabular-nums">
                {number.format(modelData.soporte_2025.dentro)} de {number.format(modelData.soporte_2025.total)}
              </dd>
            </div>
          </dl>}
          {Object.keys(modelData.retrospectiva_2025).length > 0 && <section aria-labelledby="sales-metrics-title" className="space-y-3">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <h3 id="sales-metrics-title" className="font-semibold">Comparación retrospectiva</h3>
              <div className="w-full sm:w-56"><FormField id="sales-scope" label="Grupo evaluado">
                <select id="sales-scope" className={fieldControl} value={scope} onChange={e => setScope(e.target.value as keyof typeof segments)}>
                  {Object.entries(segments).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
                </select>
              </FormField></div>
            </div>
            <p className="text-xs text-slate-600 sm:hidden">Desliza la tabla para ver todas las métricas.</p>
            <div className="overflow-x-auto rounded-lg border border-slate-200 focus-visible:outline-offset-[-3px]"
              tabIndex={0} role="region" aria-label="Métricas del modelo y baselines">
              <table className="data-table">
                <caption className="caption-bottom border-t border-slate-200 px-3 py-2 text-left text-xs text-slate-600">
                  Errores en PEN. Sesgo = estimado − observado.
                </caption>
                <thead><tr>
                  <th scope="col">Método</th>
                  {["N", "MAE", "RMSE", "Mediana error abs.", "R²", "Sesgo"].map(t => <th key={t} scope="col" className="text-right">{t}</th>)}
                </tr></thead>
                <tbody>{Object.entries(modelData.retrospectiva_2025).filter(([key]) => key in modelData.etiquetas)
                  .map(([key, m]) => {
                    const scores = m[scope];
                    if (!scores) return null;
                    const selected = key === modelData.modelo;
                    return <tr key={key} className={selected ? "bg-brand-50" : undefined}>
                      <th scope="row" className={`p-3 text-left ${selected ? "bg-brand-50 text-brand-700" : ""}`}>
                        {modelData.etiquetas[key]} {selected && <StatusBadge tone="info">Seleccionado</StatusBadge>}
                      </th>
                      {[scores.n, scores.mae, scores.rmse, scores.medae, scores.r2, scores.sesgo]
                        .map((v, i) => <td key={i} className="text-right tabular-nums">{v === null ? "—" : number.format(v)}</td>)}
                    </tr>;
                  })}</tbody>
              </table>
            </div>
          </section>}
          <Notice title="Límites de la referencia" tone="warning">
            <ul className="list-disc space-y-1 pl-4">{modelData.advertencias.map(m => <li key={m}>{m}</li>)}</ul>
          </Notice>
        </>}
      </EvaluationDialog>} />
    {catalog.loading && <LoadingState label="Verificando el catálogo ENAHO…" />}
    <ErrorBox onRetry={catalog.retry}>{catalog.error}</ErrorBox>
    {catalog.data && catalog.data.estado !== "disponible" && <ErrorBox onRetry={catalog.retry}>{failures[catalog.data.estado]}</ErrorBox>}
    {expectedCatalog && <form className="card space-y-4 sm:p-5" onSubmit={submit}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-brand-100 text-brand-700"><Icon name="grid" /></span>
          <div>
            <h2 className="text-lg font-semibold leading-tight">Datos de tu negocio</h2>
            <p className="mt-0.5 text-xs text-slate-600"><span className="text-red-700">*</span> Obligatorio</p>
          </div>
        </div>
        {exampleAvailable && <button className="btn-secondary min-h-11 border-brand-100 bg-brand-50 text-brand-700 hover:bg-brand-100" type="button" onClick={loadExample}>
          <Icon name="text" className="h-4 w-4" /> Rellenar con un ejemplo
        </button>}
      </div>
      <fieldset className="min-w-0 rounded-xl border border-slate-200 bg-slate-50 px-3 pb-3 sm:px-4 sm:pb-4">
        <legend className="px-2 text-sm font-semibold text-brand-700">Actividad y registro</legend>
        <div className="mt-2 grid gap-x-4 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
          {categories.map(k => <div key={k} className={k === "ciiu4" ? "min-w-0 sm:col-span-2" : "min-w-0"}>
            <FormField id={`sales-${k}`} label={labels[k]} required hint={k === "departamento" ? undefined : hints[k]}>
              <select id={`sales-${k}`} aria-describedby={k === "departamento" ? undefined : `sales-${k}-hint`} className={fieldControl}
                required value={fields[k] ?? ""} onChange={e => setField(k, e.target.value)}>
                <option value="">Selecciona una opción</option>
                {expectedCatalog.campos[k].map(o => <option key={o.valor} value={o.valor}>
                  {o.etiqueta}{k === "ciiu4" ? ` (${o.valor})` : ""}
                </option>)}
              </select>
            </FormField>
          </div>)}
        </div>
      </fieldset>
      <fieldset className="min-w-0 rounded-xl border border-slate-200 bg-slate-50 px-3 pb-3 sm:px-4 sm:pb-4">
        <legend className="px-2 text-sm font-semibold text-brand-700">Tiempo y personas</legend>
        <div className="mt-2 grid gap-x-4 gap-y-3 sm:grid-cols-3">
          {numericFields.map(k => {
            const id = `sales-${k}`;
            const [min, max] = expectedCatalog.rangos[k];
            const value = fields[k] ?? "";
            const outside = value !== "" && (Number(value) < min || Number(value) > max);
            return <div key={k}>
              <FormField id={id} label={labels[k]} required hint={`${hints[k]} Rango de referencia: ${min}–${max}.`}>
                <input type="number" id={id} aria-describedby={outside ? `${id}-hint ${id}-range` : `${id}-hint`}
                  className={fieldControl} inputMode="numeric" required min={bounds[k][0]} max={bounds[k][1]}
                  step={1} value={value} onChange={e => setField(k, e.target.value)} />
              </FormField>
              {outside && <p id={`${id}-range`} role="status" className="mt-1 text-sm text-amber-900">
                Está fuera del rango disponible. Mantén el dato real: la consulta no devolverá una cifra.
              </p>}
            </div>;
          })}
        </div>
      </fieldset>
      <div className="flex justify-end border-t border-slate-200 pt-3">
        <button className="btn-primary min-h-11 w-full sm:w-auto" type="submit" disabled={action.loading}>
          Estimar referencia <Icon name="arrow" className="h-4 w-4" />
        </button>
      </div>
    </form>}
    {action.loading && <LoadingState label="Consultando la referencia ENAHO…" />}
    <ErrorBox>{action.error}</ErrorBox>
    <div aria-live="polite">{result && (
      result.estado === "sin_soporte" ? <Notice title="No hay suficientes datos para comparar tu negocio" tone="warning">
        <p>No se devuelve una cifra para este perfil.</p>
        <ul className="list-disc pl-5">{result.evidencia_soporte.motivos.map(m => <li key={m}>{m}</li>)}</ul>
      </Notice> : <div className="grid gap-3 sm:grid-cols-2">
        <MetricCard label="Referencia de ventas declaradas" value={pen.format(result.referencia_pen!)}
          detail={`${result.meta.fuente} · ${result.cohorte} · ${modelData?.etiquetas[result.metodo] ?? result.metodo}`} />
        <MetricCard label="Soporte del grupo y lugar" value={result.evidencia_soporte.tramo_antecedentes?.replaceAll("_", " ")}
          detail={`Antecedentes agregados; mínimo ${result.evidencia_soporte.umbral_cruce}, no un intervalo predictivo.`} />
      </div>
    )}</div>
  </div>;
}
