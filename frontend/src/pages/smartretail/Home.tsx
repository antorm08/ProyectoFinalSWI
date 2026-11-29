import { lazy, Suspense, useCallback, useState } from "react";
import { Link } from "react-router-dom";
import { marketForecast, type IndicatorId, type IndicatorStatus } from "../../api/smartretail";
import { loadSmartRetailStatus, type ModuleStatus, type State } from "../../api/smartretailStatus";
import { ChartCard, EmptyState, ErrorBox, FormField, LoadingState, MetricCard, StatusBadge } from "../../components/common";
import Icon from "../../components/Icon";
import { marketAmount, marketTrend, marketUnits } from "./marketSeries";
import { useApiQuery } from "../../hooks/useApi";
import { modules } from "../../smartretailNavigation";

const MarketChart = lazy(() => import("../../components/MarketChart"));
const stateLabels: Record<State, string> = {
  disponible: "Disponible", parcial: "Disponible en parte", ausente: "Artefacto ausente",
  invalido: "Artefacto inválido o incompatible", no_disponible: "Procesamiento no disponible",
};

function Availability({ status, loading }: { status?: ModuleStatus; loading: boolean }) {
  return <div className="space-y-1">
    <StatusBadge tone={!status ? "neutral" : status.estado === "disponible" ? "success" : "warning"}>
      {status ? stateLabels[status.estado] : loading ? "Comprobando…" : "Estado no confirmado"}
    </StatusBadge>
    {status?.texto_libre && status.corpus_oficial && <p className="text-xs text-slate-600">
      Texto libre: {stateLabels[status.texto_libre.estado]}. Corpus: {stateLabels[status.corpus_oficial.estado]}.
    </p>}
  </div>;
}

function Trend({ indicator }: { indicator: IndicatorStatus }) {
  const load = useCallback((signal: AbortSignal) => marketForecast(indicator.id, 3, signal, 12), [indicator.id]);
  const { data, loading, error, retry } = useApiQuery(load);
  if (loading) return <LoadingState label="Consultando la evolución comercial…" />;
  if (error) return <ErrorBox onRetry={retry}>{error}</ErrorBox>;
  if (!data) return null;
  const last = data.serie.find(p => p.tipo === "historico" && p.mes === data.ultimo_mes_observado);
  const source = data.meta.fuentes[0];
  const unit = marketUnits[data.unidad];
  return <div className="space-y-3">
    {last && <p data-testid="market-last" className="text-sm text-slate-700">
      <strong>Último valor observado: {marketAmount(last.valor)}</strong> · {unit} · corte {last.mes}.
      {" "}Fuente: <a className="text-brand-700 underline underline-offset-4" href={source.url}>{source.institucion}</a>.
    </p>}
    <Suspense fallback={<LoadingState label="Preparando gráfico…" />}>
      <MarketChart data={marketTrend(data.serie, data.ultimo_mes_observado)} label="Evolución comercial" unit={unit} />
    </Suspense>
    <details>
      <summary className="min-h-11 py-2 text-sm font-semibold">Ver valores del gráfico</summary>
      <div className="overflow-x-auto" role="region" tabIndex={0} aria-label="Datos de evolución comercial">
        <table className="data-table">
          <caption className="sr-only">Evolución comercial en {unit}</caption>
          <thead><tr><th scope="col">Mes</th><th scope="col">Tipo</th><th scope="col">Valor</th></tr></thead>
          <tbody>{data.serie.map(p => <tr key={p.mes}><th scope="row">{p.mes}</th>
            <td>{p.tipo === "historico" ? "Observado" : "Pronóstico"}</td><td>{marketAmount(p.valor)}</td></tr>)}</tbody>
        </table>
      </div>
    </details>
    <p className="text-sm text-slate-600">Indicador agregado, no ventas de tu negocio. Evaluación retrospectiva con rezago simulado, sin intervalos de predicción.</p>
  </div>;
}

export default function Home() {
  const { data, loading, error, retry } = useApiQuery(loadSmartRetailStatus);
  const [selected, setSelected] = useState<IndicatorId>("produce_ciiu_4711");
  const indicators = data?.indicadores ?? [];
  const indicator = indicators.find(i => i.id === selected);
  const usable = data && Object.values(data.modulos).filter(m => m.estado === "disponible" || m.estado === "parcial").length;
  return <div className="space-y-5">
    <header className="rounded-xl border border-slate-800 bg-slate-900 px-5 py-7 text-white sm:px-8 sm:py-9">
      <p className="text-xs font-semibold uppercase tracking-widest text-blue-200">Análisis comercial para pequeños negocios</p>
      <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">SmartRetail Perú</h1>
      <p className="mt-3 max-w-3xl text-base leading-relaxed text-slate-200">
        Te damos la bienvenida. Las cifras económicas y comerciales pueden estar dispersas o ser difíciles de interpretar.
        Aquí puedes consultar tendencias, comparar actividades similares y encontrar lo esencial de los boletines oficiales.
      </p>
      <p className="mt-3 text-sm text-slate-300">Para comerciantes minoristas independientes, pequeños emprendimientos y asesores empresariales.</p>
    </header>

    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {loading && <LoadingState label="Verificando modelos y fuentes locales…" />}
    {data && <div className="grid gap-3 sm:grid-cols-3">
      <MetricCard label="Módulos utilizables" value={`${usable} / ${modules.length}`} detail="Incluye funciones parcialmente disponibles." icon="layers" />
      <MetricCard label="Categorías visuales admitidas" value={data.categorias_visuales ?? "—"} detail="Grocery Store Dataset · taxonomía frescos-v1." icon="image" />
      <MetricCard label="Documentos oficiales disponibles" value={data.documentos_oficiales ?? "—"} detail={data.edicion_corpus ? `INEI y PRODUCE · ${data.edicion_corpus}.` : "Corpus de INEI y PRODUCE."} icon="text" />
    </div>}

    <section aria-labelledby="tools-title">
      <h2 id="tools-title" className="mb-1 text-lg font-bold">Herramientas de análisis</h2>
      <p className="mb-3 text-sm text-slate-600">Elige la herramienta que necesitas. Puedes usar cada módulo por separado.</p>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {modules.map(m => <article key={m.id} className="card flex flex-col gap-3">
          <div className="flex items-center gap-2"><span className="rounded-lg bg-brand-50 p-2 text-brand-700"><Icon name={m.icon} className="h-5 w-5" /></span>
            <h3 className="font-semibold">{m.label}</h3></div>
          <p className="text-sm text-slate-600">{m.use}</p>
          <dl className="mb-auto space-y-1 text-sm text-slate-700">
            <div><dt className="inline font-semibold">Entrada: </dt><dd className="inline">{m.input}</dd></div>
            <div><dt className="inline font-semibold">Resultado: </dt><dd className="inline">{m.output}</dd></div>
          </dl>
          <Availability status={data?.modulos[m.id]} loading={loading} />
          <Link to={m.to} className="btn-secondary self-start">
            Abrir {m.label} <Icon name="arrow" className="h-4 w-4 shrink-0" />
          </Link>
        </article>)}
      </div>
    </section>

    <ChartCard title="Evolución comercial" description="Doce meses observados y tres de pronóstico desde el corte del indicador seleccionado.">
      {indicators.filter(i => !i.disponible).map(i => <p key={i.id} className="mb-2 text-sm text-slate-700">
        {i.etiqueta}: {stateLabels[i.motivo === "snapshot_invalido" ? "invalido" : "ausente"]}.
      </p>)}
      {indicators.length > 0 &&
        <div className="mb-3 max-w-md"><FormField id="home-market" label="Indicador comercial">
          <select id="home-market" className="input" value={indicator?.id ?? ""} onChange={e => setSelected(e.currentTarget.value as IndicatorId)}>
            {!indicator && <option value="" disabled>Selecciona un indicador</option>}
            {indicators.map(i => <option key={i.id} value={i.id}>{i.etiqueta}</option>)}
          </select>
        </FormField></div>}
      {indicator?.disponible ?
        <Trend key={indicator.id} indicator={indicator} />
        : !loading && <EmptyState icon="chart" title="Serie no disponible"
          description={indicators.some(i => i.disponible)
            ? "Puedes seleccionar otro indicador. Cada serie tiene su propia fuente y unidad."
            : "No hay un snapshot de mercado confirmado. Las demás herramientas se pueden consultar por separado."} />}
    </ChartCard>
  </div>;
}
