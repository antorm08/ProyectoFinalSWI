import type { MarketPoint, Unit } from "../../api/smartretail";

export const marketUnits: Record<Unit, string> = {
  PEN_MILLONES: "Millones de soles",
  INDICE_2007_100: "Puntos de índice (2007 = 100)",
};

const formatter = new Intl.NumberFormat("es-PE", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
export const marketAmount = (value: number | null) => value === null ? "—" : formatter.format(value);

export type GraphRow = { mes: string; observado: number | null; pronostico: number | null };

export function marketTrend(points: MarketPoint[], lastMonth: string): GraphRow[] {
  return points.map(p => ({
    mes: p.mes,
    observado: p.tipo === "historico" ? p.valor : null,
    pronostico: p.tipo === "pronostico" || p.mes === lastMonth ? p.valor : null,
  }));
}
