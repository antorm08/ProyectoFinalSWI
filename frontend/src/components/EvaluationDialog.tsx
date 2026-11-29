import { useId, useRef, useState, type ReactNode } from "react";
import Icon from "./Icon";

export default function EvaluationDialog({
  id, title = "Detalles y evaluación del modelo", eyebrow, children,
}: {
  id?: string;
  title?: string;
  eyebrow: string;
  children: ReactNode;
}) {
  const generatedId = useId();
  const dialogId = id ?? generatedId;
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);

  return <>
    <button type="button" className="btn-secondary min-h-11" aria-haspopup="dialog" aria-controls={dialogId}
      onClick={() => { dialog.current?.showModal(); setOpen(true); }}>
      <Icon name="chart" className="h-4 w-4" />{title}
    </button>
    <dialog ref={dialog} id={dialogId} aria-labelledby={`${dialogId}-title`} onClose={() => setOpen(false)}
      className="fixed inset-0 m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%_-_2rem)] max-w-4xl grid-rows-[auto_minmax(0,1fr)] overflow-hidden rounded-2xl border border-slate-200 bg-white p-0 text-slate-900 shadow-xl open:grid backdrop:bg-slate-950/55">
      <div className="flex items-center justify-between gap-3 bg-slate-900 p-4 text-white sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <span className="hidden size-10 shrink-0 place-items-center rounded-xl bg-white/10 text-blue-200 sm:grid"><Icon name="chart" /></span>
          <div>
            <p className="text-xs font-semibold text-blue-200">{eyebrow}</p>
            <h2 id={`${dialogId}-title`} className="text-base font-semibold sm:text-xl">{title}</h2>
          </div>
        </div>
        <button type="button" aria-label="Cerrar" className="grid size-11 shrink-0 place-items-center rounded-lg border border-slate-500 text-white hover:bg-white/10 focus-visible:outline-blue-300"
          onClick={() => dialog.current?.close()}><Icon name="close" /></button>
      </div>
      <div className="min-h-0 min-w-0 space-y-4 overflow-y-auto overscroll-contain p-4 sm:p-6">
        {open && children}
      </div>
    </dialog>
  </>;
}
