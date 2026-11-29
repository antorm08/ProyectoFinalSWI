import { useState, type FormEvent } from "react";
import { api, type PeruMontoOutput } from "../api/client";
import { EmptyState, ErrorBox, FormField, LoadingState, PageHeader } from "../components/common";
import { useApiAction, useApiQuery } from "../hooks/useApi";

const currency = new Intl.NumberFormat("es-ES", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const money = (value: number) => `S/ ${currency.format(value)}`;

export default function PeruMontos() {
  const catalog = useApiQuery(api.peruMontoCatalog);
  const action = useApiAction<PeruMontoOutput>();
  const [family, setFamily] = useState("");
  const [ruc, setRuc] = useState("");
  const entities = catalog.data?.familias.find((entry) => entry.familia === family)?.entidades ?? [];
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!family || !entities.some((entity) => entity.ruc_entidad === ruc)) return;
    void action.run((signal) => api.estimatePeruMonto({ familia: family, ruc_entidad: ruc }, signal));
  };
  return <>
    <PageHeader title="Estimación experimental de montos de compra" eyebrow="M1 Perú · Simulador académico retrospectivo"
      subtitle="Modelo de regresión supervisada entrenado con órdenes oficiales de PERÚ COMPRAS." />
    <p className="mb-4 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm leading-6 text-amber-950">
      <strong>Uso académico.</strong> Estimación experimental basada en antecedentes históricos. No constituye una cotización, presupuesto oficial ni referencia confiable para una compra individual.
    </p>
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <form className="card min-w-0 space-y-3" aria-labelledby="peru-form-title" aria-busy={catalog.loading || action.loading} onSubmit={submit}>
        <h2 id="peru-form-title" className="section-title">Datos de la orden</h2>
        {catalog.loading && <LoadingState label="Cargando catálogos históricos…" />}
        <ErrorBox>{catalog.error}</ErrorBox>
        {catalog.error && <button type="button" className="btn-secondary" onClick={catalog.retry}>Recargar catálogos</button>}
        <FormField id="peru-family" label="Familia de productos">
          <select id="peru-family" className="input w-full min-w-0" required value={family}
            disabled={!catalog.data || action.loading} onChange={(e) => { action.reset(); setFamily(e.target.value); setRuc(""); }}>
            <option value="" disabled>Selecciona una familia</option>
            {catalog.data?.familias.map((item) => <option key={item.familia} value={item.familia}>{item.familia}</option>)}
          </select>
        </FormField>
        <FormField id="peru-entity" label="Entidad compradora">
          <select id="peru-entity" className="input w-full min-w-0" required value={ruc}
            disabled={!entities.length || action.loading} aria-describedby="peru-catalog-help"
            onChange={(e) => { action.reset(); setRuc(e.target.value); }}>
            <option value="" disabled>Selecciona una entidad</option>
            {entities.map((entity) => <option key={entity.ruc_entidad} value={entity.ruc_entidad}>{entity.nombre} · {entity.ruc_entidad}</option>)}
          </select>
        </FormField>
        <p id="peru-catalog-help" className="text-sm leading-5 text-slate-600">
          {catalog.data ? `Solo aparecen pares con al menos ${catalog.data.minimo_antecedentes} órdenes en el ajuste congelado. No es una garantía de precisión.` :
            "Las opciones provienen del ajuste histórico; no se aceptan entidades fuera del catálogo."}
        </p>
        <button type="submit" className="btn w-full sm:w-auto" disabled={!catalog.data || !family || !ruc || action.loading}>
          {action.loading ? "Estimando…" : "Estimar monto"}
        </button>
      </form>
      <section className="card min-w-0" aria-labelledby="peru-result-title" aria-busy={action.loading}>
        <h2 id="peru-result-title" className="section-title mb-3">Resultado experimental</h2>
        <ErrorBox>{action.error}</ErrorBox>
        {action.loading ? <LoadingState label="Ejecutando el modelo congelado…" /> : action.data ?
          <div className="space-y-3" role="status">
            <div className="rounded-lg bg-brand-50 p-4">
              <p className="text-sm text-slate-600">Monto total estimado de una orden (PEN)</p>
              <p className="mt-1 break-words text-3xl font-bold tabular-nums text-brand-700">{money(action.data.monto_estimado_pen)}</p>
            </div>
            <p className="text-sm text-slate-600">{action.data.antecedentes_par} órdenes del par en el ajuste histórico. Versión: {action.data.version}.</p>
          </div> : !action.error && <EmptyState icon="chart" title="Aún no hay una estimación" description="Selecciona una familia y una entidad del catálogo histórico." />}
      </section>
    </div>

    <section className="card mt-4 space-y-3" aria-labelledby="peru-evaluation">
      <h2 id="peru-evaluation" className="section-title">Evaluación retrospectiva · 2025</h2>
      <p className="text-sm text-slate-600">Fuente: PERÚ COMPRAS 2022–2025 · 91 110 órdenes evaluadas en 2025.</p>
      <dl className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ["MAE · Gradient Boosting", money(17757.08)],
          ["MAE · Mediana histórica familia–entidad", money(17718.41)],
          ["RMSE · Gradient Boosting", money(216580.66)],
          ["R² · Gradient Boosting", "−0,00100"],
        ].map(([label, value]) => <div key={label} className="rounded-lg bg-slate-50 p-3">
          <dt className="text-sm text-slate-600">{label}</dt><dd className="text-lg font-semibold tabular-nums text-slate-900">{value}</dd>
        </div>)}
      </dl>
      <p className="text-sm leading-6 text-slate-700"><strong>El modelo no superó a la mediana histórica.</strong> En 2025 subestimó las órdenes de mayor monto. El MAE es un promedio de errores absolutos, no un margen máximo ni un intervalo para una orden.</p>
      <details className="border-t border-slate-200">
        <summary className="min-h-11 cursor-pointer py-3 text-sm font-semibold text-brand-700">Metodología y diagnóstico</summary>
        <div className="space-y-2 text-sm leading-6 text-slate-700">
          <p>HistGradientBoostingRegressor sobre log1p del monto total. Solo usa familia y entidad. Se seleccionó con cortes trimestrales de 2024, y se congeló al 1 de enero de 2025. El último lote incluido fue noviembre de 2024; el rezago de publicación es simulado.</p>
          <p>No usa cantidades, proveedor ni condiciones de la orden final. Estima un monto individual; SARIMAX pronostica cantidades agregadas de órdenes.</p>
          <a className="inline-flex min-h-11 items-center font-semibold text-brand-700 underline" href={api.peruMontoDiagnosticUrl} target="_blank" rel="noreferrer">Abrir gráfico histórico de evaluación (PNG, nueva pestaña)</a>
        </div>
      </details>
    </section>
  </>;
}
