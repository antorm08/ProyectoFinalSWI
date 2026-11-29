import { request } from "./client";

export const numericFields = ["antiguedad_meses", "personas_ocupadas", "meses_operados_12m"] as const;
export const categories = ["ciiu4", "departamento", "lugar", "registro", "contabilidad"] as const;
export type Category = typeof categories[number];
export type NumericField = typeof numericFields[number];
type Availability = "disponible" | "artefacto_ausente" | "artefacto_incompatible" | "modelo_no_aprobado";
type Option = { valor: string; etiqueta: string };
export type SalesProfile = Record<Category, string> & Record<NumericField, number>;
type Catalog = { estado: Availability; campos: Record<Category, Option[]>; rangos: Record<NumericField, [number, number]> };
type Score = { n: number; mae: number; rmse: number; medae: number; r2: number | null; sesgo: number };
type ModelScores = { comun: Score | null; ponderado: Score | null; cola: Score | null; todos: Score | null };
export type SalesInfo = {
  estado: Availability; modelo: string | null; referencia: string | null; candidato_diagnostico: string | null;
  etiquetas: Record<string, string>; desarrollo_2024: Record<string, ModelScores>;
  retrospectiva_2025: Record<string, ModelScores>; soporte_2025: { total: number; dentro: number } | null;
  advertencias: string[];
};
export type SaleResult = {
  estado: "estimado" | "sin_soporte"; referencia_pen: number | null; moneda: "PEN"; metodo: string; cohorte: string;
  evidencia_soporte: { tramo_antecedentes: string | null; umbral_cruce: number; motivos: string[] };
  meta: { fuente: string; evaluacion: string; advertencias: string[] };
};

const BASE = "/smartretail/v1/estimacion";
export const salesCatalog = (signal: AbortSignal) => request<Catalog>(`${BASE}/catalogos`, { signal });
export const salesInfo = (signal: AbortSignal) => request<SalesInfo>(`${BASE}/modelo`, { signal });
export const salesEstimate = (input: SalesProfile, signal: AbortSignal) => request<SaleResult>(`${BASE}/ventas-referencia`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input), signal,
});
