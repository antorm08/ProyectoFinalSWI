import { useCallback, useState } from "react";
import { marketCatalog, marketForecast, type Horizon, type IndicatorId } from "../../api/smartretail";
import MarketChart from "../../components/MarketChart";
import { marketAmount as amount, marketTrend, marketUnits as labels } from "./marketSeries";
import { ChartCard, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import EvaluationDialog from "../../components/EvaluationDialog";
import Icon from "../../components/Icon";
import { useApiQuery } from "../../hooks/useApi";

const scenarios = {
  principal: "Ventana principal",
  rezago_simulado: "Rezago simulado de un mes",
  choque_2020_2021: "Choque 2020–2021",
} as const;

function MarketResult({ indicator, horizon }: { indicator: IndicatorId; horizon: Horizon }) {
  const load = useCallback((signal: AbortSignal) => marketForecast(indicator, horizon, signal), [indicator, horizon]);
  const { data, error, loading, retry } = useApiQuery(load);
  const [scenario, setScenario] = useState<keyof typeof scenarios>("principal");
  if (loading) return <LoadingState label="Cargando serie y pronóstico…" />;
  if (error) return <ErrorBox onRetry={retry}>{error}</ErrorBox>;
  if (!data) return null;

  const { unidad, meta, serie } = data;
  const unit = labels[unidad];
  const source = meta.fuentes[0];
  const history = serie.filter((p) => p.tipo === "historico");
  const future = serie.filter((p) => p.tipo === "pronostico");
  const last = history.at(-1)!;
  const trend = marketTrend(serie, last.mes);
  const evaluation = data.evaluacion.filter((r) => r.horizonte_meses === horizon && r.escenario === scenario);
  const backtest = data.observado_vs_pronostico.filter((p) => p.horizonte_meses === horizon);

  return <div className="space-y-4">
    <div className="card flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-3">
        <span className="rounded-lg bg-brand-50 p-2 text-brand-700"><Icon name="database" /></span>
        <div>
          <a className="text-sm font-semibold text-brand-700 underline underline-offset-4" href={source.url}>{source.institucion} · {source.edicion}</a>
          <p className="mt-1 text-xs text-slate-600">Publicación de referencia: {source.fecha_publicacion}</p>
        </div>
      </div>
      <EvaluationDialog eyebrow="Pronóstico del mercado · Evaluación retrospectiva">
        <div className="grid gap-3 sm:grid-cols-2">
          <MetricCard label="Algoritmo seleccionado:" value={data.metodo} detail={`Serie: ${meta.snapshot_id}`} />
          <MetricCard label="Referencia a un mes" value={data.referencia} detail={source.publicacion_nota} icon="database" />
        </div>
        <ChartCard title="Observado frente a pronosticado" description={`Backtest principal a ${horizon} ${horizon === 1 ? "mes" : "meses"}, con cifras revisadas. No es una prueba independiente.`}>
          <MarketChart data={backtest} label="Gráfico de evaluación retrospectiva" unit={unit} />
          <details className="mt-2"><summary className="min-h-11 cursor-pointer py-2 text-sm font-semibold">Ver comparación retrospectiva por mes</summary>
            <table className="data-table"><caption className="sr-only">Resultados retrospectivos · {unit}</caption>
              <thead><tr><th scope="col">Mes</th><th scope="col">Observado</th><th scope="col">Pronóstico</th></tr></thead>
              <tbody>{backtest.map((p) => <tr key={p.mes}><th scope="row" className="p-3 text-left font-medium">{p.mes}</th>
                <td>{amount(p.observado)}</td><td>{amount(p.pronostico)}</td></tr>)}</tbody>
            </table>
          </details>
        </ChartCard>
        <ChartCard title="Métricas y referencias" description={`Horizonte: ${horizon} ${horizon === 1 ? "mes" : "meses"}. MAE, RMSE y sesgo en ${unit.toLowerCase()}; MASE sin unidad. Ajustes fallidos excluidos del cálculo, no del conteo.`}>
          <div className="mb-3 max-w-sm"><FormField id="market-scenario" label="Escenario de evaluación">
            <select id="market-scenario" className="input min-h-11" value={scenario} onChange={(e) => setScenario(e.currentTarget.value as keyof typeof scenarios)}>
              {Object.entries(scenarios).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </FormField></div>
          <div className="overflow-x-auto rounded-lg border border-slate-200" tabIndex={0} role="region" aria-label="Comparación de métricas por algoritmo">
            <table className="data-table">
              <caption className="px-3 py-2 text-left text-sm">{evaluation[0]?.desde} a {evaluation[0]?.hasta}</caption>
              <thead><tr>{["Algoritmo", "MAE", "RMSE", "MASE", "Sesgo", "Evaluados", "Fallidos"].map((title) => <th scope="col" key={title}>{title}</th>)}</tr></thead>
              <tbody>{evaluation.map((r) => <tr key={r.modelo} className={r.modelo === data.modelo.id ? "bg-brand-50" : undefined}>
                <th scope="row" className="p-3 text-left font-medium">{r.etiqueta} {r.modelo === data.modelo.id && <StatusBadge tone="info">Seleccionado</StatusBadge>}</th>
                <td>{amount(r.mae)}</td><td>{amount(r.rmse)}</td><td>{amount(r.mase)}</td><td>{amount(r.sesgo)}</td><td>{r.n}</td><td>{r.fallidos}</td></tr>)}</tbody>
            </table>
          </div>
        </ChartCard>
        <Notice title="Límites del pronóstico" tone="warning">
          <ul className="list-disc space-y-1 pl-4">{meta.advertencias.map((note) => <li key={note}>{note}</li>)}</ul>
        </Notice>
      </EvaluationDialog>
    </div>
    <div className="grid gap-3 sm:grid-cols-3">
      <MetricCard label="Último valor observado" value={amount(last.valor)} detail={`${last.mes} · ${unit}`} />
      <MetricCard label="Primer valor pronosticado" value={amount(future[0].valor)} detail={`${future[0].mes} · ${unit}`} icon="arrow" />
      <MetricCard label="Fecha de corte" value={data.ultimo_mes_observado}
        detail={`Serie mensual · Desde ${source.cobertura.desde}`} icon="database" />
    </div>
    <ChartCard title="Histórico y pronóstico" description={`${unit}. Proyección retrospectiva sin intervalos de predicción.`}>
      <MarketChart data={trend} label="Gráfico de histórico y pronóstico" unit={unit} />
      <div className="overflow-x-auto">
        <table className="data-table">
          <caption className="pb-2 text-left text-sm font-semibold">Valores futuros · {unit}</caption>
          <thead><tr><th scope="col">Mes</th><th scope="col">Pronóstico</th></tr></thead>
          <tbody>{future.map((p) => <tr key={p.mes}><th scope="row" className="p-3 text-left font-medium">{p.mes}</th><td>{amount(p.valor)}</td></tr>)}</tbody>
        </table>
      </div>
      <details className="mt-3"><summary className="min-h-11 cursor-pointer py-2 text-sm font-semibold">Ver valores históricos</summary>
        <table className="data-table"><caption className="sr-only">Valores históricos · {unit}</caption>
          <thead><tr><th scope="col">Mes</th><th scope="col">Observado</th></tr></thead>
          <tbody>{history.map((p) => <tr key={p.mes}><th scope="row" className="p-3 text-left font-medium">{p.mes}</th><td>{amount(p.valor)}</td></tr>)}</tbody>
        </table>
      </details>
    </ChartCard>
  </div>;
}

export default function Market() {
  const { data, error, loading, retry } = useApiQuery(marketCatalog);
  const [selection, setSelection] = useState<IndicatorId | null>(null);
  const [horizon, setHorizon] = useState<Horizon>(1);
  const indicators = data?.indicadores ?? [];
  const indicator = indicators.find((x) => x.id === selection) ?? indicators.find((x) => x.disponible) ?? indicators[0];
  return <div className="mx-auto max-w-6xl">
    <PageHeader eyebrow="SmartRetail Perú · Series temporales" title="Pronóstico del mercado peruano"
      subtitle="Consulta la tendencia y estacionalidad de dos indicadores comerciales peruanos. No estima ventas de establecimientos individuales."
      actions={<StatusBadge tone="info">Datos mensuales</StatusBadge>} />
    {loading && <LoadingState label="Comprobando disponibilidad de indicadores…" />}
    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {indicator && <>
      <div className="card mb-4 grid gap-4 sm:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <FormField id="market-indicator" label="Indicador comercial">
          <select id="market-indicator" className="input min-h-11" value={indicator.id} onChange={(e) => setSelection(e.currentTarget.value as IndicatorId)}>
            {indicators.map((x) => <option key={x.id} value={x.id}>{x.etiqueta}{!x.disponible && " (no disponible)"}</option>)}
          </select>
        </FormField>
        <FormField id="market-horizon" label="Horizonte">
          <select id="market-horizon" className="input min-h-11" value={horizon} onChange={(e) => setHorizon(Number(e.currentTarget.value) as Horizon)}>
            <option value={1}>1 mes</option><option value={2}>2 meses</option><option value={3}>3 meses</option>
          </select>
        </FormField>
      </div>
      {indicator.disponible
        ? <MarketResult key={`${indicator.id}-${horizon}`} indicator={indicator.id} horizon={horizon} />
        : <ErrorBox onRetry={retry}>{indicator.motivo === "snapshot_invalido"
          ? "El snapshot del indicador es incompatible o no supera la verificación de integridad."
          : "El snapshot del indicador no está instalado."} No hay valores que mostrar.</ErrorBox>}
    </>}
  </div>;
}
