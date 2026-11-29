import type { IconName } from "./components/Icon";

export const modules = [
  { id: "M1", to: "/smartretail/estimacion", label: "Estimación comercial", icon: "chart", use: "Compara ventas declaradas de actividades similares.", input: "Actividad, ubicación y características del negocio.", output: "Referencia transversal en soles o aviso de falta de soporte." },
  { id: "M2", to: "/smartretail/mercado", label: "Pronóstico del mercado", icon: "chart", use: "Consulta la evolución del comercio peruano.", input: "Un indicador oficial y un horizonte de uno a tres meses.", output: "Serie mensual y pronóstico del indicador agregado." },
  { id: "M3", to: "/smartretail/catalogacion", label: "Catalogación inteligente", icon: "image", use: "Clasifica fotografías de productos frescos.", input: "Foto de un producto de la taxonomía admitida.", output: "Hasta tres alternativas que puedes revisar o descartar." },
  { id: "M4", to: "/smartretail/perfiles", label: "Perfiles empresariales", icon: "users", use: "Explora diferencias operativas y de gestión entre grupos.", input: "Una cohorte ENAHO.", output: "Perfiles agregados y centroides, sin clasificación individual." },
  { id: "M5", to: "/smartretail/documentos", label: "Asistente documental", icon: "text", use: "Lee lo esencial de un texto o boletín.", input: "Texto en español o documento oficial del catálogo.", output: "Oraciones extraídas, con citas por página cuando corresponda." },
] as const satisfies readonly { id: string; to: string; label: string; icon: IconName; use: string; input: string; output: string }[];

export const navigation = [{ to: "/", label: "Inicio", icon: "grid" } as const, ...modules];
