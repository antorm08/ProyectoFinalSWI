import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

const title = "Estimación experimental de montos de compra";
const family = "ÚTILES DE ESCRITORIO, PAPELES Y CARTONES";
const ruc = "20221150733";

test("M1 Perú: formulario React, metodología y recuperación sin artefacto", async ({ page }) => {
  let unavailable = true;
  await page.route("**/api/peru/v1/montos/catalogos", async (route) => {
    if (unavailable) await route.fulfill({ status: 503, json: { detail: "Falta candidato_offline.joblib del simulador peruano." } });
    else await route.continue();
  });
  await page.goto("/peru/montos");
  await expect(page.getByRole("heading", { level: 1, name: title })).toBeVisible();
  await expect(page.getByRole("alert")).toContainText("Falta candidato_offline.joblib");
  await expect(page.getByLabel("Familia de productos")).toBeDisabled();
  await expect(page.getByLabel("Entidad compradora")).toBeDisabled();
  await expect(page.getByRole("button", { name: "Estimar monto" })).toBeDisabled();
  await expect(page.getByText("Monto total estimado de una orden (PEN)")).toHaveCount(0);
  unavailable = false;
  await page.getByRole("button", { name: "Recargar catálogos" }).click();
  await expect(page.getByLabel("Familia de productos")).toBeEnabled();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByText("Metodología y diagnóstico", { exact: true }).click();
  await expect(page.getByText(/HistGradientBoostingRegressor sobre log1p/)).toBeVisible();
  await expect(page.getByRole("link", { name: /Abrir gráfico histórico/ })).toBeVisible();
});

test("M1 Perú: inferencia real, transparencia y navegación separada de Olist", async ({ page }, info) => {
  await page.goto("/peru/montos");
  const familyField = page.getByLabel("Familia de productos");
  const entityField = page.getByLabel("Entidad compradora");
  const submit = page.getByRole("button", { name: "Estimar monto" });
  await expect(page.getByRole("heading", { level: 1, name: title })).toBeVisible();
  await expect(page.getByText(/No constituye una cotización, presupuesto oficial ni referencia confiable/)).toBeVisible();
  await expect(page.getByText("PEN · Perú")).toBeVisible();
  await expect(entityField).toBeDisabled();
  await familyField.selectOption(family);
  await entityField.selectOption(ruc);
  const pending = page.waitForResponse((res) => res.url().endsWith("/api/peru/v1/montos/estimar") && res.request().method() === "POST");
  await submit.click();
  const result = await pending;
  expect(result.status()).toBe(200);
  expect(result.request().postDataJSON()).toEqual({ familia: family, ruc_entidad: ruc });
  const payload = await result.json();
  expect(payload).toMatchObject({ moneda: "PEN", modo: "simulador_academico_retrospectivo", antecedentes_par: 247 });
  expect(payload.monto_estimado_pen).toBeCloseTo(813.3568056061044, 7);
  await expect(page.getByText("S/ 813,36", { exact: true })).toBeVisible();
  await expect(page.getByText("S/ 17.757,08", { exact: true })).toBeVisible();
  await expect(page.getByText("S/ 17.718,41", { exact: true })).toBeVisible();
  await expect(page.getByText("S/ 216.580,66", { exact: true })).toBeVisible();
  await expect(page.getByText("−0,00100", { exact: true })).toBeVisible();
  await expect(page.getByText(/El modelo no superó a la mediana histórica/)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  const audit = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
  expect(audit.violations.map((v) => v.id)).toEqual([]);
  await page.screenshot({ path: info.outputPath("m1-peru-estimacion.png"), fullPage: true });
  const another = await familyField.locator("option").evaluateAll((opts) =>
    opts.map((opt) => (opt as HTMLOptionElement).value).find((value) => value && !value.endsWith("PAPELES Y CARTONES")));
  expect(another).toBeTruthy();
  await familyField.selectOption(another!);
  await expect(entityField).toHaveValue("");
  await expect(submit).toBeDisabled();
  await expect(page.getByText("S/ 813,36", { exact: true })).toHaveCount(0);
  const menu = page.getByRole("button", { name: "Abrir navegación" });
  if (await menu.isVisible()) await menu.click();
  await page.getByRole("link", { name: "Tiempo de entrega", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Tiempo de entrega", exact: true, level: 1 })).toBeVisible();
  await expect(page.getByText("BRL · Brasil")).toBeVisible();
});
