import { useState, type FormEvent } from "react";
import { documentCatalog, documentTechnique, summarizeDocument, type DocumentSummary, type Method } from "../../api/documents";
import { ChartCard, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import EvaluationDialog from "../../components/EvaluationDialog";
import Icon from "../../components/Icon";
import { useApiAction, useApiQuery } from "../../hooks/useApi";

const names = { lead_k: "Lead-k", textrank: "TextRank", textrank_mmr: "TextRank + MMR" };
const percent = new Intl.NumberFormat("es-PE", { style: "percent", maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 3 });

function Evaluation() {
  const { data, error, loading, retry } = useApiQuery(documentTechnique);
  return <ChartCard title="Técnica y evaluación" description="Diagnóstico retrospectivo sobre secciones ya inspeccionadas. La evaluación humana de cobertura y coherencia sigue pendiente.">
    {loading && <LoadingState label="Cargando evaluación…" />}
    <ErrorBox onRetry={retry}>{error}</ErrorBox>
    {data && <>
      <div className="mb-4 rounded-xl border border-brand-100 bg-brand-50 p-3">
        <p className="text-xs font-semibold text-brand-700">Técnica predeterminada provisional</p>
        <p className="mt-1 font-semibold">{data.nombre}</p>
        <p className="mt-1 text-sm text-slate-700">{data.descripcion}</p>
      </div>
      {data.metricas.length ? <div className="overflow-x-auto rounded-lg border border-slate-200" tabIndex={0} role="region" aria-label="Comparación de técnicas">
        <table className="data-table">
          <caption className="px-3 py-2 text-left text-sm">Menor redundancia significa menor similitud léxica, no mayor calidad semántica.</caption>
          <thead><tr>{["Técnica", "Casos", "Fidelidad literal", "Cifras y fechas", "Trazabilidad", "Orden", "Redundancia", "Compresión", "Mediana (ms)"].map(x => <th key={x} scope="col">{x}</th>)}</tr></thead>
          <tbody>{data.metricas.map(x => <tr key={x.tecnica} className={x.tecnica === data.id ? "bg-brand-50" : undefined}>
            <th scope="row" className="p-3 text-left">{names[x.tecnica]} {x.tecnica === data.id && <StatusBadge tone="info">Predeterminada</StatusBadge>}</th>
            <td>{x.casos}</td><td>{percent.format(x.fidelidad_literal)}</td><td>{percent.format(x.fidelidad_numerica)}</td>
            <td>{percent.format(x.trazabilidad)}</td><td>{percent.format(x.orden)}</td>
            <td>{decimal.format(x.redundancia_media)}</td><td>{percent.format(x.ratio_compresion_medio)}</td><td>{decimal.format(x.mediana_ms)}</td>
          </tr>)}</tbody>
        </table>
      </div> : <p className="text-sm text-slate-600">No hay métricas instaladas del corpus.</p>}
    </>}
  </ChartCard>;
}

export default function Documents() {
  const catalog = useApiQuery(documentCatalog);
  const summary = useApiAction<DocumentSummary>();
  const [mode, setMode] = useState("texto");
  const [text, setText] = useState("");
  const [id, setId] = useState("");
  const [section, setSection] = useState("");
  const [n, setN] = useState(3);
  const [method, setMethod] = useState<Method>("textrank_mmr");
  const docs = catalog.data?.documentos ?? [];
  const document = docs.find((d) => d.id === id) ?? docs[0];
  const ready = mode === "texto" ? text.trim().length >= 20 : Boolean(document);
  const result = summary.data;
  const source = result?.documento;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!ready) return;
    if (mode === "texto") {
      void summary.run(signal => summarizeDocument({ texto: text, n_oraciones: n, tecnica: method }, signal));
    } else {
      void summary.run(signal => summarizeDocument({ documento_id: document.id, seccion_id: section || undefined, n_oraciones: n, tecnica: method }, signal));
    }
  };

  return <div className="mx-auto max-w-6xl space-y-4">
    <PageHeader eyebrow="SmartRetail Perú · Análisis documental" title="Resumen de documentos comerciales"
      subtitle="Extrae oraciones de un texto en español o de boletines oficiales peruanos. No genera recomendaciones ni admite subir archivos."
      actions={<EvaluationDialog title="Técnica y evaluación" eyebrow="Asistente documental · Diagnóstico">
        <Evaluation />
      </EvaluationDialog>} />
    <form className="card space-y-4" onSubmit={submit}>
      <div className="flex items-center gap-3">
        <span className="rounded-lg bg-brand-50 p-2 text-brand-700"><Icon name="text" /></span>
        <h2 className="font-semibold">Prepara tu resumen</h2>
      </div>
      <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3 md:grid-cols-3">
        <FormField id="doc-mode" label="Modalidad">
          <select className="input min-h-11" id="doc-mode" value={mode} onChange={e => { setMode(e.target.value); summary.reset(); }}>
            <option value="texto">Texto libre</option><option value="oficial">Documentos oficiales</option>
          </select>
        </FormField>
        <FormField id="doc-n" label="Longitud del resumen">
          <select className="input min-h-11" id="doc-n" value={n} onChange={e => { setN(Number(e.target.value)); summary.reset(); }}>
            {Array.from({ length: 15 }, (_, i) => <option key={i + 1} value={i + 1}>{i + 1} {i ? "oraciones" : "oración"}</option>)}
          </select>
        </FormField>
        <FormField id="doc-method" label="Técnica de resumen">
          <select className="input min-h-11" id="doc-method" value={method}
            onChange={e => { setMethod(e.target.value as Method); summary.reset(); }}>
            <option value="textrank_mmr">TextRank + MMR (provisional)</option>
            <option value="textrank">TextRank</option>
            <option value="lead_k">Lead-k (referencia)</option>
          </select>
        </FormField>
      </div>
      {mode === "texto" ? <FormField id="doc-text" label="Texto en español" hint="Entre 20 y 200.000 caracteres. No pegues datos confidenciales.">
        <textarea id="doc-text" aria-describedby="doc-text-hint" placeholder="Pega aquí el texto que quieres resumir…" className="input min-h-40 resize-y"
          value={text} minLength={20} maxLength={200000} required
          onChange={e => { setText(e.target.value); summary.reset(); }} />
      </FormField> : <>
        {catalog.loading && <LoadingState label="Verificando corpus oficial…" />}
        <ErrorBox onRetry={catalog.retry}>{catalog.error}</ErrorBox>
        {catalog.data && !catalog.data.disponible && <ErrorBox onRetry={catalog.retry}>
          {catalog.data.motivo === "corpus_ausente" ? "El corpus oficial no está instalado." : "El corpus oficial no supera la verificación."} Puedes usar texto libre.
        </ErrorBox>}
        {document && <>
          <div className="grid gap-3 sm:grid-cols-2">
            <FormField id="doc-id" label="Documento oficial">
              <select className="input min-h-11" id="doc-id" value={document.id} onChange={e => { setId(e.target.value); setSection(""); summary.reset(); }}>
                {docs.map(d => <option key={d.id} value={d.id}>{d.titulo}</option>)}
              </select>
            </FormField>
            <FormField id="doc-section" label="Sección">
              <select className="input min-h-11" id="doc-section" value={section} onChange={e => { setSection(e.target.value); summary.reset(); }}>
                <option value="">Toda la narración curada</option>
                {document.secciones.map(s => <option key={s.id} value={s.id}>{s.titulo}</option>)}
              </select>
            </FormField>
          </div>
          <p className="text-sm text-slate-600">{document.institucion} · Datos de {document.periodo_referencia}. No se incluyen tablas ni gráficos; máximo 5 citas por solicitud y hasta la mitad de las oraciones elegibles.</p>
        </>}
      </>}
      <div className="flex justify-end border-t border-slate-200 pt-3">
        <button type="submit" className="btn-primary min-h-11 w-full sm:w-auto" disabled={!ready || summary.loading}>
          Generar resumen <Icon name="arrow" className="h-4 w-4" />
        </button>
      </div>
    </form>
    {summary.loading && <LoadingState label="Extrayendo oraciones…" />}
    <ErrorBox>{summary.error}</ErrorBox>
    {result && <>
      <ChartCard title="Resumen extractivo" description={`Técnica: ${names[result.tecnica]}. ${result.oraciones_resumen} de ${result.oraciones_originales} oraciones elegibles.`}>
        <p className="break-words rounded-r-lg border-l-4 border-brand-600 bg-brand-50/60 p-4 text-base leading-relaxed text-slate-800">{result.resumen}</p>
        {source && <div className="mt-4 border-t border-slate-200 pt-3 text-sm text-slate-700">
          <p><strong>{source.titulo}</strong> · {source.institucion}</p>
          <p>Publicado: {source.fecha_publicacion}. Datos: {source.periodo_referencia}.</p>
          <a className="text-brand-700 underline underline-offset-4" href={source.url}>Abrir PDF oficial</a>
        </div>}
      </ChartCard>
      <div className="grid gap-3 sm:grid-cols-3">
        <MetricCard label="Palabras originales" value={String(result.palabras_originales)} detail="En la entrada analizada" />
        <MetricCard label="Palabras del resumen" value={String(result.palabras_resumen)} detail="En las oraciones elegidas" />
        <MetricCard label="Ratio de compresión" value={percent.format(result.ratio_compresion)} detail="Palabras del resumen / original" />
      </div>
      <ChartCard title="Oraciones seleccionadas" description={source ? "Las páginas corresponden al visor del PDF; se indica el folio si difiere." : "Texto proporcionado por el usuario, sin fuentes ni páginas atribuidas."}>
        <ol className="space-y-2">{result.citas.map(c => <li key={c.orden} className="flex items-start gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm leading-6">
          <span className="grid size-7 shrink-0 place-items-center rounded-md bg-brand-100 font-semibold text-brand-700" aria-hidden="true">{c.orden}</span>
          <div className="min-w-0 break-words">{c.texto}
          {source && c.pagina !== null && <>
            {" "}<a className="font-medium text-brand-700 underline underline-offset-4" href={`${source.url}#page=${c.pagina}`}>Página PDF {c.pagina}</a>
            {c.folio_impreso !== c.pagina && c.folio_impreso !== null && ` (folio impreso ${c.folio_impreso})`}
          </>}
          </div>
        </li>)}</ol>
      </ChartCard>
      <Notice title="Alcance del resumen" tone="warning"><ul className="list-disc pl-5">{result.advertencias.map(x => <li key={x}>{x}</li>)}</ul></Notice>
    </>}
  </div>;
}
