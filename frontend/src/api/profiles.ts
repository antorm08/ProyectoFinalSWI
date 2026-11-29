import { request } from "./client";

type State = "disponible" | "artefacto_ausente" | "artefacto_incompatible" | "sin_configuracion_aprobada";
export type Catalog = { estado: State; cohortes: number[]; fuente: string; snapshot_id: string | null; advertencias: string[] };
type Distribution = { celdas: { codigo: string; etiqueta: string; n: number; proporcion: number }[]; suprimidas: boolean };
export type Profile = {
  id: string; nombre: string; n: number; proporcion: number; proporcion_ponderada: number | null;
  medianas: { antiguedad_meses: number; personas_ocupadas: number; meses_operados_12m: number };
  registro_proporcion: number | null; ventas_mediana_pen: number | null;
  lugar_mayoritario: string; contabilidad_mayoritaria: string;
  distribuciones: Record<"lugar" | "contabilidad" | "registro" | "actividad" | "departamento", Distribution>;
  pca1: number; pca2: number;
};
type Algorithm = "kmeans" | "ward" | "reglas";
export type Cohort = {
  cohorte: number; n_incluidos: number; n_excluidos: number; k: number; metodo: Algorithm; perfiles: Profile[];
  varianza_pca: [number, number]; evaluacion: { silhouette: number; ari_estabilidad: number; ari_transferencia: number | null };
};
type Scores = {
  algoritmo: Algorithm; k: number; silhouette: number; davies_bouldin: number; calinski_harabasz: number;
  segundos_ajuste: number; n_por_grupo: (number | null)[]; bootstrap_ari: { mediana: number; min: number; max: number } | null;
  semillas_ari: { mediana: number } | null; sensibilidad_ari: Record<string, number>; rechazos: string[];
};
export type Model = Catalog & {
  variables: string[];
  evaluacion: { baseline: Scores; candidatos: Scores[]; seleccion: Scores | null; transferencia: { ari_reajuste: number } | null } | null;
};

const BASE = "/smartretail/v1/perfiles";
export const profileCatalog = (signal: AbortSignal) => request<Catalog>(`${BASE}/cohortes`, { signal });
export const profileModel = (signal: AbortSignal) => request<Model>(`${BASE}/modelo`, { signal });
export const profileCohort = (year: number, signal: AbortSignal) => request<Cohort>(`${BASE}?cohorte=${year}`, { signal });
