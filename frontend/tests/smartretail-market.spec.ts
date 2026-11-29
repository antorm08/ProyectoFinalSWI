import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const api = "http://localhost:8000/api/smartretail/v1/mercado";
const indicators = [
  { id: "produce_ciiu_4711", unit: "Millones de soles", cutoff: "2026-08" },
  { id: "bcrp_pn01767am", unit: "Puntos de índice (2007 = 100)", cutoff: "2026-09" },
];

test("consulta los dos indicadores reales, horizontes 1–3 y los gráficos", async ({ page, request }) => {
  const response = await request.get(`${api}/indicadores`);
  expect(response.ok()).toBeTruthy();
  expect((await response.json()).indicadores.map((i: { disponible: boolean }) => i.disponible)).toEqual([true, true]);
  await page.goto("/smartretail/mercado");
  await expect(page).toHaveURL(/\/smartretail\/mercado$/);
  await expect(page.getByRole("heading", { name: "Pronóstico del mercado peruano" })).toBeVisible();

  for (const item of indicators) {
    await page.getByLabel("Indicador comercial").selectOption(item.id);
    for (const horizon of [1, 2, 3]) {
      await page.getByLabel("Horizonte", { exact: true }).selectOption(String(horizon));
      const rows = page.getByRole("table", { name: `Valores futuros · ${item.unit}`, exact: true }).locator("tbody tr");
      await expect(rows).toHaveCount(horizon);
      const returned = await request.get(`${api}/pronostico?indicador=${item.id}&horizonte_meses=${horizon}`);
      expect(returned.ok()).toBeTruthy();
      const source = await returned.json();
      expect(source.ultimo_mes_observado).toBe(item.cutoff);
      const future: { mes: string; valor: number }[] = source.serie.slice(-horizon);
      const format = new Intl.NumberFormat("es-PE", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      for (const [i, point] of future.entries()) {
        await expect(rows.nth(i)).toContainText(point.mes);
        await expect(rows.nth(i)).toContainText(format.format(point.valor));
      }
      await expect(page.getByRole("img", { name: /Gráfico de histórico y pronóstico/ }).locator(".recharts-line-curve")).toHaveCount(2);
      const trigger = page.getByRole("button", { name: "Detalles y evaluación del modelo" });
      const dialog = page.getByRole("dialog", { name: "Detalles y evaluación del modelo" });
      await expect(dialog).toBeHidden();
      await trigger.click();
      await expect(dialog.getByRole("img", { name: /Gráfico de evaluación retrospectiva/ }).locator(".recharts-line-curve")).toHaveCount(2);
      await expect(dialog.getByText(source.metodo, { exact: true }).first()).toBeVisible();
      await expect(dialog.getByRole("columnheader", { name: "MASE" })).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(trigger).toBeFocused();
    }
  }
  await page.getByRole("button", { name: "Detalles y evaluación del modelo" }).click();
  await page.getByLabel("Escenario de evaluación").selectOption("rezago_simulado");
  await expect(page.getByRole("region", { name: /Comparación de métricas/ }).locator("tbody tr")).toHaveCount(6);
  expect((await new AxeBuilder({ page }).include("dialog[open]").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
  await page.getByRole("button", { name: "Cerrar", exact: true }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  const results = await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze();
  expect(results.violations).toEqual([]);
});

test("un 503 de inferencia muestra el motivo y no presenta resultados", async ({ page }) => {
  await page.route("**/api/smartretail/v1/mercado/pronostico?**", (route) => route.fulfill({
    status: 503,
    json: { detail: { codigo: "snapshot_invalido", mensaje: "El snapshot no supera la comprobación." } },
  }));
  await page.goto("/smartretail/mercado");
  await expect(page.getByRole("alert")).toContainText("El snapshot no supera la comprobación.");
  await expect(page.getByRole("table", { name: /Valores futuros/ })).toHaveCount(0);
});
