import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { marketAmount, type GraphRow } from "../pages/smartretail/marketSeries";

export default function MarketChart({ data, label, unit }: { data: GraphRow[]; label: string; unit: string }) {
  return <div className="h-64 min-w-0 w-full sm:h-80" role="img" aria-label={`${label}. Serie observada continua y pronóstico discontinuo. Unidad: ${unit}.`}>
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <LineChart data={data} margin={{ top: 10, right: 12, bottom: 0, left: 2 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey="mes" minTickGap={34} tick={{ fontSize: 11 }} />
        <YAxis width={58} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(value: number) => `${marketAmount(value)} · ${unit}`} />
        <Legend />
        <Line type="linear" dataKey="observado" name="Observado" stroke="#334155" dot={false} strokeWidth={2}
          isAnimationActive={false} />
        <Line type="linear" dataKey="pronostico" name="Pronóstico" stroke="#1d4ed8" dot={false}
          strokeDasharray="6 4" strokeWidth={2.5} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
