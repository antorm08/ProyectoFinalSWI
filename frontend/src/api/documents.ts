import { request } from "./client";

export type Method = "lead_k" | "textrank" | "textrank_mmr";
export type DocumentInfo = {
  id: string; titulo: string; institucion: string; url: string; publicacion_url: string;
  fecha_publicacion: string; periodo_referencia: string; paginas: number[];
  condiciones: string; extraccion: string; limitaciones: string;
  secciones: { id: string; titulo: string; paginas: number[]; oraciones: number; palabras: number }[];
};
export type DocumentSummary = {
  resumen: string; oraciones_originales: number; oraciones_resumen: number; palabras_originales: number;
  palabras_resumen: number; ratio_compresion: number; tecnica: Method; advertencias: string[];
  documento: DocumentInfo | null;
  citas: { texto: string; pagina: number | null; folio_impreso: number | null; seccion: string | null; orden: number }[];
};
type Technique = {
  id: Method; nombre: string; descripcion: string; evaluacion_humana: "pendiente";
  metricas: { tecnica: Method; casos: number; fidelidad_literal: number; fidelidad_numerica: number;
    trazabilidad: number; orden: number; redundancia_media: number; ratio_compresion_medio: number; mediana_ms: number }[];
};
type Catalog = { disponible: boolean; motivo: "corpus_ausente" | "corpus_invalido" | null; documentos: DocumentInfo[] };
type Body = ({ texto: string } | { documento_id: string; seccion_id?: string }) & { n_oraciones: number; tecnica?: Method };
const BASE = "/smartretail/v1/documentos";

export const documentCatalog = (signal: AbortSignal) => request<Catalog>(BASE, { signal });
export const documentTechnique = (signal: AbortSignal) => request<Technique>(`${BASE}/tecnica`, { signal });
export const summarizeDocument = (body: Body, signal: AbortSignal) => request<DocumentSummary>(`${BASE}/resumir`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
});
