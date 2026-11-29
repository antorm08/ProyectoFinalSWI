// Cliente HTTP para la API de CommerceAI (FastAPI).
const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000/api";

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new Error("No se pudo conectar con la API. Comprueba que el backend esté disponible e inténtalo de nuevo.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail: unknown = body.detail;
    const message = typeof detail === "string" ? detail : Array.isArray(detail)
      ? detail.map((item) => `${Array.isArray(item.loc) ? item.loc.filter((part: unknown) => part !== "body" && part !== "query").join(" · ") : "Campo"}: ${item.msg ?? "Valor no válido"}`).join(". ")
      : detail && typeof detail === "object" && "mensaje" in detail && typeof detail.mensaje === "string"
        ? detail.mensaje
        : `La API devolvió un error (${res.status}). Inténtalo de nuevo.`;
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// ---- Tipos ----
export interface Health {
  status: string;
  datos_olist: Record<string, boolean>;
  modelos: Record<string, boolean>;
}
export interface DelayInput {
  precio: number; flete: number; peso_g: number; n_items: number; dias_estimados: number;
  estado_cliente: string; estado_vendedor: string; mes: number; dia_semana: number;
}
export interface DelayOutput { probabilidad_retraso: number; nivel_riesgo: string; modelo_entrenado: boolean }
export type DeliveryDurationInput = Pick<DelayInput, "precio" | "flete" | "peso_g" | "n_items" | "estado_cliente" | "estado_vendedor"> & (
  { fecha_compra: string; mes?: never; dia_semana?: never } |
  { fecha_compra?: never; mes: number; dia_semana: number }
);
export interface DeliveryDurationOutput {
  dias_entrega_estimados: number;
  fecha_llegada_estimada: string | null;
  modelo: string;
  experimental: boolean;
  mae_desarrollo_dias: number;
  mae_agosto_retrospectivo_dias: number;
}
export interface PeruMontoInput { familia: string; ruc_entidad: string }
export interface PeruMontoOutput {
  monto_estimado_pen: number; moneda: "PEN"; modo: "simulador_academico_retrospectivo";
  modelo: "HistGradientBoostingRegressor"; version: string; corte_ajuste: string;
  artefacto_sha256: string; antecedentes_par: number;
}
export interface PeruMontoCatalog {
  version: string; corte_ajuste: string; minimo_antecedentes: number;
  familias: { familia: string; entidades: { ruc_entidad: string; nombre: string; antecedentes: number }[] }[];
}
export interface ForecastPoint {
  fecha: string; valor: number; tipo: "historico" | "pronostico";
  /** Extremos de la banda de incertidumbre; nulos en los puntos históricos. */
  inferior: number | null; superior: number | null;
}
export interface DemandMetrics {
  mae: number; mase: number;
  /** MAE relativo a repetir la última semana: por debajo de 1 la bate. */
  rel_mae: number;
  cobertura_80: number | null; baseline_mae: number | null; periodo: string;
}
export interface DemandOutput {
  serie: ForecastPoint[]; modelo_entrenado: boolean; modelo: string;
  nivel_confianza: number | null;
  /** Último día con datos: el pronóstico empieza al siguiente. */
  ancla: string | null;
  ventana: { inicio?: string; fin?: string; dias?: number; pedidos?: number } | null;
  metricas: DemandMetrics | null;
}
export interface ProductScore { categoria: string; confianza: number }
export interface ProductOutput {
  categoria: string; confianza: number; top3: ProductScore[];
  /** true si la confianza no alcanza el umbral de revisión manual. */
  baja_confianza: boolean; umbral_confianza: number; modelo_entrenado: boolean;
}
export interface SellerRow {
  seller_id?: string; cluster: number; etiqueta: string; n_pedidos: number; facturacion: number;
  nota_media: number; tasa_retraso: number; dias_entrega_medio: number; n_vendedores?: number;
}
export interface SellersOutput { modelo_entrenado: boolean; clusters: SellerRow[]; vendedores: SellerRow[] }
export interface TemaDetectado { tema: string; etiqueta: string; menciones: number; porcentaje: number; porcentaje_plataforma?: number | null }
export interface SummaryOutput { resumen: string; oraciones_originales: number; oraciones_resumen: number; temas?: TemaDetectado[] }
export interface FraseRepresentativa { texto: string; repeticiones: number; temas: string[] }
export interface ReviewInsights extends SummaryOutput {
  ambito: "vendedor" | "categoria" | "plataforma"; identificador: string | null; etiqueta: string;
  resenas_totales: number; resenas_con_comentario: number; nota_media: number; distribucion_notas: Record<string, number>;
  pct_reclamos: number; pct_elogios: number; pct_reclamos_plataforma: number; resumen_ejecutivo: string;
  reclamos: FraseRepresentativa[]; elogios: FraseRepresentativa[]; temas_reclamos: TemaDetectado[]; temas_elogios: TemaDetectado[];
  advertencias: string[];
}
export interface ReviewOptions {
  vendedores: { seller_id: string; resenas_con_comentario: number; nota_media: number }[];
  categorias: { categoria: string; etiqueta: string; resenas_con_comentario: number }[];
}

// ---- Endpoints ----
export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }),
  predictDelay: (d: DelayInput, signal?: AbortSignal) => request<DelayOutput>("/delay/predict", { ...json(d), signal }),
  predictDeliveryDuration: (d: DeliveryDurationInput, signal?: AbortSignal) =>
    request<DeliveryDurationOutput>("/delay/predict-duration", { ...json(d), signal }),
  peruMontoCatalog: (signal?: AbortSignal) => request<PeruMontoCatalog>("/peru/v1/montos/catalogos", { signal }),
  estimatePeruMonto: (d: PeruMontoInput, signal?: AbortSignal) =>
    request<PeruMontoOutput>("/peru/v1/montos/estimar", { ...json(d), signal }),
  peruMontoDiagnosticUrl: `${BASE}/peru/v1/montos/diagnostico`,
  forecast: (horizonte: number, historico = 90, nivel = 0.8, signal?: AbortSignal) =>
    request<DemandOutput>(`/demand/forecast?horizonte=${horizonte}&historico=${historico}&nivel=${nivel}`, { signal }),
  classifyProduct: (file: File, signal?: AbortSignal) => {
    const fd = new FormData();
    fd.append("imagen", file);
    return request<ProductOutput>("/products/classify", { method: "POST", body: fd, signal });
  },
  sellers: (signal?: AbortSignal) => request<SellersOutput>("/sellers/clusters", { signal }),
  summarize: (texto: string, n_oraciones: number, signal?: AbortSignal) => request<SummaryOutput>("/reviews/summarize", { ...json({ texto, n_oraciones }), signal }),
  summarizeSeller: (id: string, n: number, signal?: AbortSignal) => request<ReviewInsights>(`/reviews/seller/${encodeURIComponent(id)}?n_oraciones=${n}`, { signal }),
  summarizeCategory: (categoria: string, n: number, signal?: AbortSignal) => request<ReviewInsights>(`/reviews/category/${encodeURIComponent(categoria)}?n_oraciones=${n}`, { signal }),
  reviewsOverview: (n: number, signal?: AbortSignal) => request<ReviewInsights>(`/reviews/overview?n_oraciones=${n}`, { signal }),
  reviewOptions: (signal?: AbortSignal) => request<ReviewOptions>("/reviews/options", { signal }),
};
