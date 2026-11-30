import { useEffect, useRef, useState } from "react";
import { classifyFresh, freshModel, type FreshModel, type FreshResult } from "../../api/fresh";
import { ChartCard, EmptyState, ErrorBox, FormField, LoadingState, MetricCard, Notice, PageHeader, StatusBadge } from "../../components/common";
import EvaluationDialog from "../../components/EvaluationDialog";
import Icon from "../../components/Icon";
import { useApiAction, useApiQuery } from "../../hooks/useApi";

const names: Record<string, string> = {
  mayoria: "Clase mayoritaria", color_logistica: "Regresión logística de color",
  mobilenet_congelada: "MobileNetV2 · cabeza entrenada", mobilenet_parcial: "MobileNetV2 · ajuste parcial",
};
const pct = new Intl.NumberFormat("es-PE", { style: "percent", maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 3 });
// Fotos naturales del test oficial de Grocery Store Dataset (MIT, © 2019 Marcus Klasson); ver public/ejemplos-frescos/LICENSE.
const EJEMPLOS = [
  { slug: "manzana", label: "Manzana" },
  { slug: "naranja", label: "Naranja" },
  { slug: "pera", label: "Pera" },
  { slug: "pimiento", label: "Pimiento" },
  { slug: "papa", label: "Papa" },
  { slug: "tomate", label: "Tomate" },
] as const;
const ejemploUrl = (slug: string) => `${import.meta.env.BASE_URL}ejemplos-frescos/${slug}.jpg`;
const score = (value: number | null) => value === null ? "—" : pct.format(value);

function Evaluation({ model }: { model: FreshModel }) {
  const [split, setSplit] = useState<"validacion" | "prueba_revisitada">("prueba_revisitada");
  const rows = model[split];
  const best = model.modelo ? rows[model.modelo] : null;
  if (!best) return null;
  return <div className="space-y-4">
    <div className="grid gap-3 sm:grid-cols-2">
      <MetricCard label="Modelo seleccionado" value={model.modelo && names[model.modelo]} detail="Clasificación de productos frescos" />
      <MetricCard label="F1 macro" value={score(best.f1_macro)}
        detail={split === "validacion" ? "Validación" : "Prueba oficial revisitada"} icon="image" />
    </div>
    <ChartCard title="Evaluación del clasificador" description="La prueba oficial ya se consultó en el piloto. La validación externa con fotos peruanas está pendiente.">
      <div className="mb-3 max-w-sm"><FormField id="fresh-split" label="Partición de evaluación">
        <select id="fresh-split" className="input min-h-11" value={split} onChange={e => setSplit(e.target.value as typeof split)}>
          <option value="prueba_revisitada">Prueba oficial revisitada</option><option value="validacion">Validación</option>
        </select>
      </FormField></div>
      {model.dataset && <p className="mb-3 text-sm">Fuente: <a className="font-medium text-brand-700 underline" href={model.dataset.url}>{model.dataset.nombre}</a>.</p>}
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Comparación de modelos de frescos">
        <table className="data-table"><caption className="sr-only">Comparación de modelos</caption>
          <thead><tr>{["Modelo", "Exactitud", "Exactitud balanceada", "Precisión macro", "Recall macro", "F1 macro"].map(h => <th key={h} scope="col">{h}</th>)}</tr></thead>
          <tbody>{Object.entries(rows).map(([id, m]) => <tr key={id} className={id === model.modelo ? "bg-brand-50" : undefined}>
            <th scope="row" className="p-3 text-left">{names[id] ?? id} {id === model.modelo && <StatusBadge tone="info">Seleccionado</StatusBadge>}</th>
            {[m.accuracy, m.balanced_accuracy, m.precision_macro, m.recall_macro, m.f1_macro].map((v, i) => <td key={i}>{score(v)}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
      {model.revision && <p className="mt-3 text-sm">Umbral fijado con validación: {score(model.revision.umbral)}.
        {" "}Cobertura: {score(model.revision[split].cobertura)}. Exactitud entre sugerencias aceptadas: {score(model.revision[split].accuracy_aceptadas)}.</p>}
      {model.rendimiento && <p className="mt-1 text-sm">CPU: mediana local de {decimal.format(model.rendimiento.extremo_a_extremo.p50_ms)} ms al decodificar y clasificar una foto; no incluye HTTP.</p>}
    </ChartCard>
    <ChartCard title="Resultados por categoría y matriz de confusión" description="Filas: categoría real. Columnas: categoría predicha antes de aplicar la revisión manual.">
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Resultados por categoría">
        <table className="data-table"><caption className="sr-only">Precisión, recall y F1 por categoría</caption>
          <thead><tr>{["Categoría", "Precisión", "Recall", "F1", "Soporte"].map(h => <th scope="col" key={h}>{h}</th>)}</tr></thead>
          <tbody>{best.por_clase.map((row, i) => <tr key={row.clase_id}>
            <th scope="row" className="p-3 text-left">{model.categorias[i].etiqueta_es}</th>
            <td>{score(row.precision)}</td><td>{score(row.recall)}</td><td>{score(row.f1)}</td><td>{row.soporte}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Matriz de confusión de frescos">
        <table className="data-table"><caption className="sr-only">Conteos por categoría real y predicha</caption>
          <thead><tr><th scope="col">Real / predicha</th>{model.categorias.map(c => <th scope="col" key={c.clase_id}>{c.etiqueta_es}</th>)}</tr></thead>
          <tbody>{best.confusion.map((row, i) => <tr key={model.categorias[i].clase_id}>
            <th scope="row" className="p-3 text-left">{model.categorias[i].etiqueta_es}</th>
            {row.map((v, j) => <td key={model.categorias[j].clase_id} className={i === j ? "bg-brand-50 font-semibold" : undefined}>{v}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </ChartCard>
  </div>;
}

export default function FreshProducts() {
  const model = useApiQuery(freshModel);
  const request = useApiAction<FreshResult>();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [invalid, setInvalid] = useState("");
  const [choice, setChoice] = useState("");
  const [rejected, setRejected] = useState(false);
  const [loadingExample, setLoadingExample] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const installed = model.data?.estado === "disponible";
  const result = request.data;
  const resetFeedback = () => { setChoice(""); setRejected(false); };
  const selectExample = async (slug: string) => {
    request.reset(); resetFeedback(); setLoadingExample(slug);
    try {
      const res = await fetch(ejemploUrl(slug));
      if (!res.ok) throw new Error();
      const blob = await res.blob();
      const example = new File([blob], `ejemplo-${slug}.jpg`, { type: "image/jpeg" });
      if (inputRef.current) inputRef.current.value = "";
      setInvalid(""); setFile(example);
      void request.run(signal => classifyFresh(example, signal));
    } catch {
      setFile(null); setInvalid("No se pudo cargar la fotografía de ejemplo. Inténtalo de nuevo.");
    } finally {
      setLoadingExample("");
    }
  };
  return <div className="mx-auto max-w-6xl space-y-4">
    <PageHeader eyebrow="SmartRetail Perú · Catalogación visual" title="Categorías de productos frescos"
      subtitle="Carga la foto de un solo producto para obtener una sugerencia que puedas revisar. No identifica marcas, SKU ni variedades agrícolas."
      actions={installed && model.data && <EvaluationDialog eyebrow="Catalogación inteligente · Grocery Store Dataset">
        <Evaluation model={model.data} />
      </EvaluationDialog>} />
    <Notice title="Alcance limitado" tone="warning">
      El modelo no reconoce todos los productos ni evalúa maduración, calidad, precio, peso o seguridad alimentaria.
      Una puntuación alta no descarta un objeto fuera del catálogo. La generalización a comercios peruanos no se ha validado.
    </Notice>
    {model.loading && <LoadingState label="Comprobando modelo de frescos…" />}
    <ErrorBox onRetry={model.retry}>{model.error}</ErrorBox>
    {model.data && !installed && <ErrorBox onRetry={model.retry}>{model.data.advertencias[0]}</ErrorBox>}
    {installed && model.data && <>
      <div className="grid items-start gap-4 lg:grid-cols-2">
        <ChartCard title="Fotografía" description="JPEG o PNG, hasta 5 MiB y 20 megapíxeles. La foto se procesa para responder, sin guardarse en un catálogo.">
          <FormField id="fresh-photo" label="Seleccionar fotografía">
            <input ref={inputRef} id="fresh-photo" type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              className="input min-h-11 file:mr-3 file:rounded-md file:border-0 file:bg-brand-100 file:px-3 file:py-1 file:font-semibold file:text-brand-700"
              onChange={e => {
                request.reset(); resetFeedback();
                const selected = e.target.files?.[0] ?? null;
                if (selected && selected.size > 5 * 1024 * 1024) { setInvalid("La imagen excede 5 MiB."); setFile(null); }
                else { setInvalid(""); setFile(selected); }
              }} />
          </FormField>
          <ErrorBox>{invalid}</ErrorBox>
          <fieldset className="mt-3">
            <legend className="mb-2 text-xs font-semibold text-slate-600">O prueba con una foto de ejemplo</legend>
            <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
              {EJEMPLOS.map(ej => <button key={ej.slug} type="button" onClick={() => void selectExample(ej.slug)}
                disabled={request.loading || loadingExample !== ""} aria-label={`Probar con el ejemplo: ${ej.label}`}
                className="flex min-h-11 flex-col items-center gap-1 rounded-lg border border-slate-200 bg-white p-1.5 text-xs text-slate-600 transition hover:border-brand-300 hover:bg-brand-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand-600 disabled:cursor-wait disabled:opacity-60">
                <img src={ejemploUrl(ej.slug)} alt="" className="h-12 w-12 rounded object-cover" loading="lazy" />
                <span>{ej.label}</span>
              </button>)}
            </div>
          </fieldset>
          <div className="my-3 rounded-xl border border-dashed border-blue-200 bg-brand-50/60 p-2">
            {preview ? <img src={preview} className="mx-auto max-h-64 max-w-full object-contain" alt="Vista previa de la fotografía seleccionada" />
              : <EmptyState icon="image" title="Selecciona una fotografía" description="Prefiere un producto visible y un fondo sencillo." />}
          </div>
          <button className="btn-primary min-h-11 w-full sm:w-auto" type="button" disabled={!file || request.loading}
            onClick={() => { if (file) { resetFeedback(); void request.run(signal => classifyFresh(file, signal)); } }}>
            <Icon name="image" className="h-4 w-4" /> Clasificar fotografía
          </button>
        </ChartCard>
        <ChartCard title="Resultado de clasificación" description="Puedes aceptar, corregir o descartar la sugerencia.">
          {request.loading && <LoadingState label="Clasificando fotografía…" />}
          <ErrorBox>{request.error}</ErrorBox>
          {result ? <div className="space-y-3" aria-live="polite">
            {result.estado === "revisar" ? <Notice title="Revisión manual" tone="warning">La API no devuelve una categoría sugerida. Revisa las alternativas o selecciona una categoría manualmente.</Notice>
              : <div className="rounded-lg bg-brand-50 p-3"><p className="text-xs font-semibold text-brand-700">Categoría sugerida</p>
                <p className="mt-1 text-lg font-bold">{result.top_k[0].etiqueta_es}</p></div>}
            <h3 className="font-semibold">Alternativas · puntuaciones sin calibrar</h3>
             <ol className="space-y-2 text-sm">{result.top_k.map((r, index) => <li key={r.clase_id} className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
               <div className="flex items-center gap-2">
                 <span className="rounded bg-white px-2 py-0.5 text-xs font-semibold text-slate-600">{index + 1}</span>
                 <span className="flex-1 font-medium">{r.etiqueta_es}</span>
                 <strong className="tabular-nums">{score(r.puntuacion)}</strong>
               </div>
               <div aria-hidden="true" className="mt-2 h-1.5 rounded-full bg-slate-200">
                 <div className="h-full rounded-full bg-brand-700" style={{ width: `${r.puntuacion * 100}%` }} />
               </div>
             </li>)}</ol>
            <p className="text-sm text-slate-600">Estas puntuaciones no equivalen a probabilidades verificadas de acierto.</p>
            <FormField id="fresh-correction" label="Elegir otra categoría (solo esta pantalla)">
              <select id="fresh-correction" className="input min-h-11" value={choice} onChange={e => { setChoice(e.target.value); setRejected(false); }}>
                <option value="">No aplicar corrección</option>
                {model.data.categorias.map(c => <option key={c.clase_id} value={c.clase_id}>{c.etiqueta_es}</option>)}
              </select>
            </FormField>
            <button type="button" className="btn-secondary min-h-11" onClick={() => { setChoice(""); setRejected(true); }}>Rechazar resultado</button>
            {rejected && <p className="text-sm">Resultado rechazado. No se guardó ningún cambio ni se reentrenó el modelo.</p>}
            {choice && <p className="text-sm">Elección local: {model.data.categorias.find(c => c.clase_id === choice)?.etiqueta_es}. No se guarda ni reentrena el modelo.</p>}
          </div> : !request.loading && !request.error && <EmptyState icon="layers" title="Sin resultado" description="Selecciona una fotografía y solicita la clasificación." />}
        </ChartCard>
      </div>
      <ChartCard title="Categorías admitidas" description="Se excluyen sandía, camote y ajíes; la categoría pimiento se limita a morrón.">
        <ul className="flex flex-wrap gap-2">{model.data.categorias.map(c => <li key={c.clase_id}>
          <StatusBadge tone="info">{c.etiqueta_es}</StatusBadge>
        </li>)}</ul>
      </ChartCard>
    </>}
  </div>;
}
