import { useCallback, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { profileCatalog, profileCohort, profileModel, type Profile } from "../../api/profiles";
import { ChartCard, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import EvaluationDialog from "../../components/EvaluationDialog";
import Icon from "../../components/Icon";
import { useApiQuery } from "../../hooks/useApi";

const algorithms = { kmeans: "K-Means", ward: "Jerárquico Ward", reglas: "Tipología por reglas" };
const variation = {
  sin_log: "Sin log", sin_recorte: "Sin recorte", peso_cat_mitad: "Mitad del peso categórico",
  peso_cat_doble: "Doble peso categórico", sin_lugar: "Sin lugar", sin_gestion: "Sin registro ni contabilidad",
};
const dimensions = { lugar: "Lugar de operación", contabilidad: "Contabilidad", registro: "Registro", actividad: "Actividad CIIU (grupo)", departamento: "Departamento" };
const int = new Intl.NumberFormat("es-PE");
const decimal = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 3 });
const pct = new Intl.NumberFormat("es-PE", { style: "percent", maximumFractionDigits: 1 });
const pen = new Intl.NumberFormat("es-PE", { style: "currency", currency: "PEN", maximumFractionDigits: 2 });
const show = (x: number | null | undefined, fmt = decimal) => x == null ? "—" : fmt.format(x);
const palette = ["#1d4ed8", "#9a3412", "#0f766e", "#6d28d9", "#a21caf", "#475569"];
const gateReasons: Record<string, string> = {
  grupo_pequeno: "Grupo pequeño", separacion_debil: "Separación débil", rasgos_insuficientes: "Rasgos insuficientes",
  inestabilidad: "Inestabilidad", sensible_a_representacion: "Sensible a representación", regla_transferencia_no_fiel: "Centroides no fieles",
};

function Evaluation() {
  const { data, loading, error, retry } = useApiQuery(profileModel);
  const ev = data?.evaluacion;
  return <ChartCard title="Comparación de configuraciones" description="Separación interna, estabilidad y sensibilidad son diagnósticos distintos. No existen etiquetas de verdad ni se calcula accuracy.">
    {loading && <LoadingState label="Cargando evaluación…" />}
    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {!loading && !error && !ev && <p className="text-sm text-slate-600">No hay evaluación verificada instalada.</p>}
    {ev && <>
      <div className="overflow-x-auto rounded-lg border border-slate-200" tabIndex={0} role="region" aria-label="Métricas de configuraciones">
        <table className="data-table">
          <caption className="px-3 py-2 text-left text-sm">ENAHO 2024 · mismo espacio euclidiano base. Para Ward el tiempo incluye construir el árbol y cortar los cinco k.</caption>
          <thead><tr>{["Método", "k", "Silhouette", "Davies–Bouldin", "Calinski–Harabasz", "Tamaños", "ARI remuestreo", "ARI semillas", "Segundos", "Selección"].map(x => <th scope="col" key={x}>{x}</th>)}</tr></thead>
          <tbody>{[ev.baseline, ...ev.candidatos].map(x => {
            const selected = ev.seleccion?.algoritmo === x.algoritmo && ev.seleccion.k === x.k;
            return <tr key={`${x.algoritmo}-${x.k}`} className={selected ? "bg-brand-50" : undefined}>
            <th scope="row" className="p-3 text-left">{algorithms[x.algoritmo]}</th><td>{x.k}</td>
            <td>{show(x.silhouette)}</td><td>{show(x.davies_bouldin)}</td><td>{show(x.calinski_harabasz)}</td>
            <td>{x.n_por_grupo.map(v => show(v, int)).join(" / ")}</td><td>{show(x.bootstrap_ari?.mediana)}</td>
            <td>{show(x.semillas_ari?.mediana)}</td><td>{show(x.segundos_ajuste)}</td>
            <td>{selected ? <StatusBadge tone="info">Seleccionado</StatusBadge>
              : x.rechazos.map(r => gateReasons[r] ?? r).join(", ") || (x.algoritmo === "reglas" ? "Referencia" : "Elegible")}</td>
          </tr>; })}</tbody>
        </table>
      </div>
      {ev.seleccion && <div className="mt-4 text-sm">
        <h3 className="font-semibold">Sensibilidad de la configuración seleccionada (ARI)</h3>
        <p className="mt-1 text-slate-600">Un ARI bajo indica que las particiones cambian bajo esa decisión metodológica, aunque el ajuste base sea estable.</p>
        <dl className="mt-2 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(ev.seleccion.sensibilidad_ari).map(([k, v]) => <div className="rounded bg-slate-100 p-2" key={k}>
            <dt>{variation[k as keyof typeof variation] ?? k}</dt><dd className="font-semibold">{show(v)}</dd>
          </div>)}
        </dl>
        {ev.transferencia && <p className="mt-3">2025: ARI {show(ev.transferencia.ari_reajuste)} entre transferencia y reajuste en las mismas filas de 2025. No es seguimiento de negocios ni validación independiente.</p>}
      </div>}
    </>}
  </ChartCard>;
}

function DistributionTables({ profiles }: { profiles: Profile[] }) {
  const [dimension, setDimension] = useState<keyof typeof dimensions>("lugar");
  return <ChartCard title="Distribuciones agregadas" description="Los porcentajes usan todas las observaciones del perfil como denominador. Los valores visibles pueden no sumar 100 % por supresión.">
    <div className="mb-3 max-w-sm"><FormField id="profile-dim" label="Característica para comparar">
      <select className="input min-h-11" id="profile-dim" value={dimension} onChange={e => setDimension(e.target.value as keyof typeof dimensions)}>
        {Object.entries(dimensions).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select>
    </FormField></div>
    <div className="grid gap-3 md:grid-cols-2">
      {profiles.map(p => <div key={p.id} className="min-w-0">
        <table className="data-table"><caption className="pb-2 text-left font-semibold">{p.id} · {dimensions[dimension]}</caption>
          <thead><tr><th scope="col">Categoría</th><th scope="col">Observaciones</th><th scope="col">Proporción</th></tr></thead>
          <tbody>{p.distribuciones[dimension].celdas.map(row => <tr key={row.codigo}>
            <th scope="row" className="p-3 text-left">{row.etiqueta}</th><td>{show(row.n, int)}</td><td>{show(row.proporcion, pct)}</td>
          </tr>)}</tbody>
        </table>
        {p.distribuciones[dimension].suprimidas && <p className="mt-2 text-xs text-slate-600">Se ocultaron celdas para evitar revelar conteos pequeños.</p>}
      </div>)}
    </div>
  </ChartCard>;
}

function CohortView({ year, source, warnings }: { year: number; source: string; warnings: string[] }) {
  const load = useCallback((signal: AbortSignal) => profileCohort(year, signal), [year]);
  const { data, loading, error, retry } = useApiQuery(load);
  if (loading) return <LoadingState label="Cargando perfiles y centroides…" />;
  if (error) return <ErrorBox onRetry={retry}>{error}</ErrorBox>;
  if (!data) return null;
  return <div className="space-y-4">
    <div className="card flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-3">
        <span className="rounded-lg bg-brand-50 p-2 text-brand-700"><Icon name="users" /></span>
        <div><p className="font-semibold">Comparación de negocios</p><p className="text-xs text-slate-600">Hallazgos agregados · {year}</p></div>
      </div>
      <EvaluationDialog eyebrow={`Perfiles empresariales · ENAHO ${year}`}>
        <div className="grid gap-3 sm:grid-cols-2">
          <MetricCard label="Método seleccionado" value={algorithms[data.metodo]} detail={`${data.k} grupos`} icon="users" />
          <MetricCard label="Separación interna" value={show(data.evaluacion.silhouette)} detail={`Silhouette · cohorte ${year}`} />
        </div>
        <Evaluation />
        <Notice title="Límites de los perfiles" tone="warning">
          <ul className="list-disc space-y-1 pl-4">{warnings.map(t => <li key={t}>{t}</li>)}</ul>
        </Notice>
      </EvaluationDialog>
    </div>
    <div className="grid gap-3 sm:grid-cols-3">
      <MetricCard label="Observaciones analizadas" value={show(data.n_incluidos, int)} detail={`${source} ${year}`} />
      <MetricCard label="Observaciones excluidas" value={show(data.n_excluidos, int)} detail="Fuera de la población analizada" icon="database" />
      <MetricCard label="Perfiles descritos" value={data.k} detail="Grupos agregados, sin asignación individual" icon="users" />
    </div>
    <div className="grid gap-3 sm:grid-cols-2">
      {data.perfiles.map(p => <article key={p.id} className="card">
        <StatusBadge tone="info">Perfil {p.id}</StatusBadge>
        <h2 className="mb-3 mt-2 font-semibold">{p.nombre}</h2>
        <dl className="grid grid-cols-2 gap-2 text-sm">
          <div className="rounded-lg bg-slate-50 p-2"><dt className="text-xs text-slate-600">Observaciones</dt><dd className="font-semibold">{show(p.n, int)}</dd></div>
          <div className="rounded-lg bg-slate-50 p-2"><dt className="text-xs text-slate-600">Antigüedad típica</dt><dd className="font-semibold">{show(p.medianas.antiguedad_meses)} meses</dd></div>
          <div className="rounded-lg bg-slate-50 p-2"><dt className="text-xs text-slate-600">Operación típica</dt><dd className="font-semibold">{show(p.medianas.meses_operados_12m)} de 12 meses</dd></div>
          <div className="rounded-lg bg-slate-50 p-2"><dt className="text-xs text-slate-600">Contabilidad</dt><dd className="font-semibold">{p.contabilidad_mayoritaria}</dd></div>
        </dl>
      </article>)}
    </div>
    <div className="grid gap-3 lg:grid-cols-2">
      <ChartCard title="Centroides en PCA" description={`PC1 explica ${show(data.varianza_pca[0], pct)} y PC2 ${show(data.varianza_pca[1], pct)} de la varianza en 2024. Solo se muestran promedios de perfiles.`}>
        <div className="h-64 w-full min-w-0" role="img" aria-label={`Centroides agregados en PCA · ENAHO ${year}`}>
          <div className="h-full" aria-hidden="true">
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <ScatterChart margin={{ right: 14, bottom: 16, left: 0, top: 10 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="pca1" type="number" name="PC1" label={{ value: "PC1", position: "insideBottom", offset: -10 }}
                tickFormatter={value => show(value)} tick={{ fontSize: 11 }} domain={["dataMin - 0.3", "dataMax + 0.3"]} />
              <YAxis dataKey="pca2" type="number" name="PC2" label={{ value: "PC2", angle: -90, position: "insideLeft" }}
                tickFormatter={value => show(value)} tick={{ fontSize: 11 }} domain={["dataMin - 0.3", "dataMax + 0.3"]} />
              <Tooltip cursor={false} /><Legend verticalAlign="top" />
              {data.perfiles.map((p, i) => <Scatter key={p.id} name={p.id} data={[p]} fill={palette[i]} isAnimationActive={false} />)}
            </ScatterChart>
          </ResponsiveContainer>
          </div>
        </div>
      </ChartCard>
      <ChartCard title="Distribución de perfiles" description="La ponderación es un contraste dentro de la muestra; no estima el universo de negocios del Perú.">
        <div className="h-64 w-full min-w-0" role="img" aria-label={`Distribución muestral y ponderada · ENAHO ${year}`}>
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <BarChart data={data.perfiles}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="id" />
              <YAxis tickFormatter={v => pct.format(v)} domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => pct.format(v)} /><Legend />
              <Bar name="Muestral" dataKey="proporcion" fill={palette[0]} isAnimationActive={false} />
              <Bar name="Ponderada" dataKey="proporcion_ponderada" fill={palette[1]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>
    </div>
    <ChartCard title="Características por perfil" description="Medianas y proporciones descriptivas. Las ventas observadas no se usaron para agrupar.">
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Comparación de perfiles">
        <table className="data-table"><caption className="sr-only">Características de perfiles ENAHO {year}</caption>
          <thead><tr>{["Perfil", "Muestra", "Ponderada", "Antigüedad", "Personas", "Meses operados", "Registro", "Ventas (mediana)", "PC1", "PC2"].map(t => <th key={t} scope="col">{t}</th>)}</tr></thead>
          <tbody>{data.perfiles.map(p => <tr key={p.id}><th scope="row" className="p-3 text-left">{p.id}</th>
            {[show(p.proporcion, pct), show(p.proporcion_ponderada, pct), show(p.medianas.antiguedad_meses),
              show(p.medianas.personas_ocupadas), show(p.medianas.meses_operados_12m), show(p.registro_proporcion, pct),
              show(p.ventas_mediana_pen, pen), show(p.pca1), show(p.pca2)].map((v, i) => <td key={i}>{v}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </ChartCard>
    <DistributionTables profiles={data.perfiles} />
  </div>;
}

export default function Profiles() {
  const { data, loading, error, retry } = useApiQuery(profileCatalog);
  const [selected, setSelected] = useState(2024);
  const year = data?.cohortes.includes(selected) ? selected : data?.cohortes[0];
  return <div className="mx-auto max-w-6xl space-y-4">
    <PageHeader eyebrow="SmartRetail Perú · Exploración descriptiva" title="Perfiles de negocios minoristas"
      subtitle="Explora patrones operativos y prácticas de gestión en ENAHO. No asigna un perfil a personas ni califica a los negocios."
      actions={data?.estado !== undefined && data.estado !== "disponible" &&
        <EvaluationDialog eyebrow="Perfiles empresariales · ENAHO"><Evaluation /></EvaluationDialog>} />
    {loading && <LoadingState label="Verificando las cohortes ENAHO…" />}
    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {data?.estado !== undefined && data.estado !== "disponible" &&
      <ErrorBox onRetry={retry}>{data.estado === "sin_configuracion_aprobada" ? "La evaluación no respalda publicar perfiles." : data.advertencias[0]}</ErrorBox>}
    {year && data?.estado === "disponible" && <>
      <div className="card max-w-sm bg-slate-50"><FormField id="profile-year" label="Cohorte ENAHO">
        <select className="input min-h-11" id="profile-year" value={year} onChange={e => setSelected(Number(e.target.value))}>
          {data.cohortes.map(y => <option value={y} key={y}>{y} · {y === 2024 ? "Desarrollo" : "Transferencia retrospectiva"}</option>)}
        </select>
      </FormField></div>
      <CohortView key={year} year={year} source={data.fuente} warnings={data.advertencias} />
    </>}
  </div>;
}
