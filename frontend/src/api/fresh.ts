import { request } from "./client";

type Category = { clase_id: string; etiqueta_es: string; original: string; coarse_id: number };
type Score = { clase_id: string; precision: number; recall: number; f1: number; soporte: number };
type Metrics = {
  accuracy: number; balanced_accuracy: number; precision_macro: number; recall_macro: number; f1_macro: number;
  por_clase: Score[]; confusion: number[][];
};
type Coverage = { umbral: number | null; n: number; total: number; cobertura: number; accuracy_aceptadas: number | null };
export type FreshModel = {
  estado: "disponible" | "artefacto_ausente" | "artefacto_incompatible";
  modelo: string | null; categorias: Category[]; advertencias: string[];
  dataset: { nombre: string; url: string; revision: string } | null;
  validacion: Record<string, Metrics>; prueba_revisitada: Record<string, Metrics>;
  revision: { umbral: number | null; validacion: Coverage; prueba_revisitada: Coverage; fuera_taxonomia_val: { n: number; aceptadas: number } } | null;
  rendimiento: { extremo_a_extremo: { p50_ms: number; p95_ms: number; n: number }; hilos: number } | null;
  validacion_local: "pendiente";
};
export type FreshResult = {
  estado: "sugerencia" | "revisar"; categoria: string | null; revision_motivo: string | null;
  top_k: { clase_id: string; etiqueta_es: string; puntuacion: number }[];
  meta: { modelo: string; puntuaciones: "softmax_no_calibradas"; validacion_local: "pendiente" };
};
const BASE = "/smartretail/v1/catalogo";
export const freshModel = (signal: AbortSignal) => request<FreshModel>(`${BASE}/modelo`, { signal });
export function classifyFresh(file: File, signal: AbortSignal) {
  const body = new FormData();
  body.append("imagen", file);
  return request<FreshResult>(`${BASE}/clasificar`, { method: "POST", body, signal });
}
