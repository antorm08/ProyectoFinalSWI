import { useEffect, useRef, useState, type RefObject } from "react";
import type { SaleResult } from "../../api/sales";
import { EmptyState, ErrorBox, LoadingState, Notice, StatusBadge } from "../../components/common";
import Icon from "../../components/Icon";

const pen = new Intl.NumberFormat("es-PE", {
  style: "currency", currency: "PEN", minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const integer = new Intl.NumberFormat("es-PE");
const reducedMotion = "(prefers-reduced-motion: reduce)";
const durationMs = 1100;
const readableRatio = 0.98;

function AnimatedAmount({ amount, entrance }: { amount: number; entrance: RefObject<HTMLDivElement | null> }) {
  const [displayed, setDisplayed] = useState(() => window.matchMedia(reducedMotion).matches ? amount : 0);
  const text = useRef<HTMLParagraphElement>(null);

  useEffect(() => {
    const preference = window.matchMedia(reducedMotion);
    const panel = entrance.current;
    const counter = text.current;
    if (preference.matches || amount === 0 || !panel || !counter) {
      setDisplayed(amount);
      return;
    }

    let frame = 0;
    let startedAt: number | undefined;
    const tick = (timestamp: number) => {
      if (startedAt === undefined) {
        // Keep zero visible until the entrance fade and the scroll have revealed the amount.
        if (Number(getComputedStyle(panel).opacity) < readableRatio) {
          frame = window.requestAnimationFrame(tick);
          return;
        }
        startedAt = timestamp;
        visibility.disconnect();
      }
      const progress = Math.min((timestamp - startedAt) / durationMs, 1);
      const eased = 1 - (1 - progress) ** 2;
      setDisplayed(progress === 1 ? amount : amount * eased);
      if (progress < 1) frame = window.requestAnimationFrame(tick);
    };
    const visibility = new IntersectionObserver(([entry]) => {
      if (startedAt !== undefined) return;
      if (entry.intersectionRatio >= readableRatio) {
        if (!frame) frame = window.requestAnimationFrame(tick);
      } else {
        window.cancelAnimationFrame(frame);
        frame = 0;
      }
    }, { threshold: readableRatio });
    const stop = () => {
      visibility.disconnect();
      window.cancelAnimationFrame(frame);
    };
    const respectPreference = (event: MediaQueryListEvent) => {
      if (!event.matches) return;
      stop();
      setDisplayed(amount);
    };
    visibility.observe(counter);
    preference.addEventListener("change", respectPreference);
    return () => {
      stop();
      preference.removeEventListener("change", respectPreference);
    };
  }, [amount, entrance]);

  return <p ref={text} aria-hidden="true" data-testid="sales-animated-amount"
    className="mt-2 break-words text-4xl font-bold leading-tight tracking-tight tabular-nums text-white sm:text-5xl lg:text-6xl">
    {pen.format(displayed)}
  </p>;
}

function readableSupport(bracket: string | null) {
  if (bracket === "100_o_mas") return "100 o más";
  const range = bracket?.match(/^(\d+)_a_(\d+)$/);
  if (range) return `${integer.format(Number(range[1]))} a ${integer.format(Number(range[2]))}`;
  return bracket?.replaceAll("_", " ") ?? "Tramo no informado";
}

export default function SalesQueryResult({ result, loading, error, modelLabel, revision }: {
  result: SaleResult | null;
  loading: boolean;
  error: string;
  modelLabel?: string;
  revision: number;
}) {
  const section = useRef<HTMLElement>(null);
  const entrance = useRef<HTMLDivElement>(null);
  const supported = result?.estado === "estimado" && result.referencia_pen !== null ? result : null;
  const amount = supported?.referencia_pen ?? null;
  const abstained = result?.estado === "sin_soporte";

  useEffect(() => {
    if (amount === null) return;
    section.current?.scrollIntoView({ block: "start", behavior: window.matchMedia(reducedMotion).matches ? "instant" : "smooth" });
  }, [amount, revision]);

  return <section ref={section} id="sales-query-result" aria-labelledby="sales-query-title" className="card scroll-mt-4 space-y-4 sm:p-5">
    <div className="flex items-center gap-3">
      <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-brand-100 text-brand-700"><Icon name="chart" /></span>
      <h2 id="sales-query-title" className="text-lg font-semibold sm:text-xl">Resultado de tu consulta</h2>
    </div>
    <p role="status" aria-atomic="true" className="sr-only">
      {amount !== null ? `Referencia mensual de ventas: ${pen.format(amount)}`
        : abstained ? "No hay suficientes datos para comparar tu negocio." : ""}
    </p>
    {loading && <LoadingState label="Consultando la referencia ENAHO…" />}
    <ErrorBox>{error}</ErrorBox>
    {!loading && !error && !result && <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50">
      <EmptyState icon="database" title="Todavía no hay una referencia"
        description="Completa los datos de tu negocio y pulsa «Estimar referencia» para ver el resultado aquí." />
    </div>}
    {abstained && <Notice title="No hay suficientes datos para comparar tu negocio" tone="warning">
      <p>No se devuelve una cifra para este perfil.</p>
      <ul className="list-disc pl-5">{result.evidencia_soporte.motivos.map(reason => <li key={reason}>{reason}</li>)}</ul>
    </Notice>}
    {supported && amount !== null && <div key={revision} ref={entrance} data-testid="sales-result-content"
      className="space-y-3 motion-safe:transition-[opacity,translate] motion-safe:duration-300 motion-safe:ease-out motion-safe:starting:translate-y-2 motion-safe:starting:opacity-0">
      <div className="grid gap-3 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="min-w-0 rounded-xl border-t-4 border-brand-600 bg-slate-900 p-5 sm:p-6">
          <p className="flex items-center gap-2 text-sm font-semibold text-blue-200">
            <Icon name="chart" className="h-4 w-4" /> Referencia mensual de ventas
          </p>
          <AnimatedAmount amount={amount} entrance={entrance} />
          <p className="mt-3 max-w-xl text-sm leading-relaxed text-slate-200">
            Esta cifra es una referencia estadística basada en información de comercios encuestados. No representa una predicción de tus ventas futuras.
          </p>
        </div>
        <div className="min-w-0 rounded-xl border border-slate-200 bg-slate-50 p-5">
          <StatusBadge tone="info">Soporte estadístico</StatusBadge>
          <p className="mt-3 text-2xl font-bold tracking-tight">{readableSupport(supported.evidencia_soporte.tramo_antecedentes)}</p>
          <p className="mt-1 text-sm font-medium text-slate-800">Observaciones del grupo comercial y lugar de venta</p>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            El mínimo requerido es {integer.format(supported.evidencia_soporte.umbral_cruce)}. Este recuento indica cuántos antecedentes
            hay en ese grupo; no expresa confianza ni un intervalo de predicción.
          </p>
        </div>
      </div>
      <dl className="grid gap-y-3 rounded-xl border border-slate-200 px-4 py-3 text-sm sm:grid-cols-3 sm:divide-x sm:divide-slate-200 sm:px-0">
        <div className="min-w-0 sm:px-4"><dt className="text-xs font-semibold text-slate-600">Fuente</dt>
          <dd className="mt-1 font-semibold">{supported.meta.fuente} · {supported.cohorte.replace(/^ENAHO\s+/, "")}</dd></div>
        <div className="min-w-0 sm:px-4"><dt className="text-xs font-semibold text-slate-600">Período de referencia</dt>
          <dd className="mt-1 font-semibold">Mes anterior a la encuesta</dd></div>
        <div className="min-w-0 sm:px-4"><dt className="text-xs font-semibold text-slate-600">Modelo</dt>
          <dd className="mt-1 break-words font-semibold">{modelLabel ?? supported.metodo}</dd></div>
      </dl>
    </div>}
  </section>;
}
