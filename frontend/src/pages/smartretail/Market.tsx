import { useCallback, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { marketCatalog, marketForecast, type Horizon, type IndicatorId, type Unit } from "../../api/smartretail";
import { ChartCard, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import { useApiQuery } from "../../hooks/useApi";

const labels: Record<Unit, string> = {
  PEN_MILLONES: "Millones de soles",
  INDICE_2007_100: "Puntos de índice (2007 = 100)",
};
const scenarios = {
  principal: "Ventana principal",
  rezago_simulado: "Rezago simulado de un mes",
  choque_2020_2021: "Choque 2020–2021",
} as const;
const formatter = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const amount = (value: number | null) => value === null ? "—" : formatter.format(value);
type GraphRow = { mes: string; observado: number | null; pronostico: number | null };

function MarketChart({ data, label, unit }: { data: GraphRow[]; label: string; unit: string }) {
  return <div className="h-64 min-w-0 w-full sm:h-80" role="img" aria-label={`${label}. Serie observada continua y pronóstico discontinuo. Unidad: ${unit}.`}>
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <LineChart data={data} margin={{ top: 10, right: 12, bottom: 0, left: 2 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="mes" minTickGap={34} tick={{ fontSize: 11 }} />
        <YAxis width={58} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(value: number) => `${amount(value)} · ${unit}`} />
        <Legend />
        <Line type="linear" dataKey="observado" name="Observado" stroke="#334155" dot={false} strokeWidth={2}
          isAnimationActive={false} />
        <Line type="linear" dataKey="pronostico" name="Pronóstico" stroke="#1d4ed8" dot={false}
          strokeDasharray="6 4" strokeWidth={2.5} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>;
}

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
  const trend = serie.map((p) => ({
    mes: p.mes,
    observado: p.tipo === "historico" ? p.valor : null,
    pronostico: p.tipo === "pronostico" || p.mes === last.mes ? p.valor : null,
  }));
  const evaluation = data.evaluacion.filter((r) => r.horizonte_meses === horizon && r.escenario === scenario);
  const backtest = data.observado_vs_pronostico.filter((p) => p.horizonte_meses === horizon);

  return <div className="space-y-4">
    <div className="grid gap-3 sm:grid-cols-2">
      <MetricCard label="Último valor observado" value={amount(last.valor)} detail={`${last.mes} · ${unit}`} />
      <MetricCard label="Fecha de corte de la serie" value={data.ultimo_mes_observado}
        detail={`Mensual · Cobertura ${source.cobertura.desde} a ${source.cobertura.hasta}`} icon="database" />
    </div>
    <Notice title="Proyección retrospectiva" tone="warning">
      <ul className="list-disc space-y-1 pl-4">{meta.advertencias.map((note) => <li key={note}>{note}</li>)}</ul>
    </Notice>
    <div className="card text-sm leading-6 text-slate-700">
      <p><strong>Fuente oficial:</strong> <a className="font-medium text-brand-700 underline underline-offset-4" href={source.url}>{source.institucion} · {source.edicion}</a></p>
      <p><strong>Publicación de referencia:</strong> {source.fecha_publicacion}. {source.publicacion_nota}</p>
      <p><strong>Algoritmo seleccionado:</strong> {data.metodo}. <strong>Referencia a un mes:</strong> {data.referencia}.</p>
      <p><strong>Snapshot:</strong> {meta.snapshot_id}</p>
    </div>
    <ChartCard title="Histórico y pronóstico" description={`${unit}. El pronóstico empieza después del último mes observado.`}>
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
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Comparación de métricas por algoritmo">
        <table className="data-table">
          <caption className="pb-2 text-left text-sm">{evaluation[0]?.desde} a {evaluation[0]?.hasta}</caption>
          <thead><tr>{["Algoritmo", "MAE", "RMSE", "MASE", "Sesgo", "Evaluados", "Fallidos"].map((title) => <th scope="col" key={title}>{title}</th>)}</tr></thead>
          <tbody>{evaluation.map((r) => <tr key={r.modelo}><th scope="row" className="p-3 text-left font-medium">{r.etiqueta}{r.modelo === data.modelo.id && " · Seleccionado"}</th>
            <td>{amount(r.mae)}</td><td>{amount(r.rmse)}</td><td>{amount(r.mase)}</td><td>{amount(r.sesgo)}</td><td>{r.n}</td><td>{r.fallidos}</td></tr>)}</tbody>
        </table>
      </div>
    </ChartCard>
  </div>;
}

export default function Market() {
  const { data, error, loading, retry } = useApiQuery(marketCatalog);
  const [selection, setSelection] = useState<IndicatorId | null>(null);
  const [horizon, setHorizon] = useState<Horizon>(1);
  const indicators = data?.indicadores ?? [];
  const indicator = indicators.find((x) => x.id === selection) ?? indicators.find((x) => x.disponible) ?? indicators[0];
  return <>
    <PageHeader eyebrow="SmartRetail Perú · Series temporales" title="Pronóstico del mercado peruano"
      subtitle="Consulta la tendencia y estacionalidad de dos indicadores comerciales peruanos. No estima ventas de establecimientos individuales."
      actions={<StatusBadge tone="info">Datos mensuales</StatusBadge>} />
    {loading && <LoadingState label="Comprobando disponibilidad de indicadores…" />}
    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {indicator && <>
      <div className="card mb-4 grid gap-3 sm:grid-cols-2">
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
  </>;
}
