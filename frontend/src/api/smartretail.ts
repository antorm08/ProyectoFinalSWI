import { request } from "./client";

export type Unit = "PEN_MILLONES" | "INDICE_2007_100";
export type IndicatorId = "produce_ciiu_4711" | "bcrp_pn01767am";
export type Horizon = 1 | 2 | 3;
export type IndicatorStatus = {
  id: IndicatorId; etiqueta: string; institucion: string; unidad: Unit; disponible: boolean;
  ultimo_mes_observado: string | null; modelo: string | null; motivo: string | null;
};
export type MarketPoint = {
  mes: string; valor: number; tipo: "historico" | "pronostico"; inferior: null; superior: null;
};
export type EvaluationMetric = {
  escenario: "principal" | "rezago_simulado" | "choque_2020_2021";
  horizonte_meses: Horizon; modelo: string; etiqueta: string; desde: string; hasta: string;
  n: number; fallidos: number; n_mase: number;
  mae: number | null; rmse: number | null; mase: number | null; sesgo: number | null;
};
export type MarketForecast = {
  indicador: IndicatorId; unidad: Unit; frecuencia: "mensual"; ultimo_mes_observado: string;
  horizonte_meses: Horizon; serie: MarketPoint[];
  metodo: string; referencia: string;
  modelo: { id: string; etiqueta: string; configuracion: Record<string, unknown> };
  evaluacion: EvaluationMetric[];
  observado_vs_pronostico: { mes: string; observado: number; pronostico: number; horizonte_meses: Horizon }[];
  meta: {
    modo: "retrospectivo_snapshot_revisado"; snapshot_id: string; modelo_id: string; advertencias: string[];
    fuentes: { id: string; institucion: string; url: string; edicion: string; fecha_publicacion: string;
      publicacion_nota: string; cobertura: { desde: string; hasta: string } }[];
  };
};

const MARKET = "/smartretail/v1/mercado";

export const marketCatalog = (signal: AbortSignal) =>
  request<{ indicadores: IndicatorStatus[] }>(`${MARKET}/indicadores`, { signal });

export function marketForecast(indicator: IndicatorId, horizon: Horizon, signal: AbortSignal, history?: number) {
  const query = new URLSearchParams({ indicador: indicator, horizonte_meses: String(horizon) });
  if (history !== undefined) query.set("historico_meses", String(history));
  return request<MarketForecast>(`${MARKET}/pronostico?${query}`, { signal });
}
