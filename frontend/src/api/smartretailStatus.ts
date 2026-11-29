import { request } from "./client";
import type { IndicatorStatus } from "./smartretail";

export type State = "disponible" | "parcial" | "ausente" | "invalido" | "no_disponible";
type Capability = { estado: State };
export type ModuleStatus = Capability & { texto_libre: Capability | null; corpus_oficial: Capability | null };
type SystemStatus = {
  modulos: Record<"M1" | "M2" | "M3" | "M4" | "M5", ModuleStatus>;
  indicadores: IndicatorStatus[];
  categorias_visuales: number | null;
  documentos_oficiales: number | null;
  edicion_corpus: string | null;
};
export const loadSmartRetailStatus = (signal: AbortSignal) => request<SystemStatus>("/smartretail/v1/estado", { signal });
