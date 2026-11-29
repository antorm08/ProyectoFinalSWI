import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const api = "http://localhost:8000/api/smartretail/v1/perfiles";

test("explora cohortes reales, centroides, distribuciones y evaluación", async ({ page }) => {
  await page.goto("/smartretail/perfiles");
  const field = page.getByLabel("Cohorte ENAHO");
  await expect(field).toHaveValue("2024");
  for (const year of ["2024", "2025"]) {
    const response = await page.request.get(`${api}?cohorte=${year}`);
    expect(response.ok()).toBeTruthy();
    const body = await response.json();
    await field.selectOption(year);
    await expect(page.getByRole("img", { name: `Centroides agregados en PCA · ENAHO ${year}` }).locator(".recharts-scatter-symbol")).toHaveCount(body.k);
    await expect(page.getByRole("img", { name: `Distribución muestral y ponderada · ENAHO ${year}` }).locator(".recharts-bar-rectangle")).toHaveCount(body.k * 2);
    await expect(page.getByRole("region", { name: "Comparación de perfiles" }).locator("tbody tr")).toHaveCount(body.k);
    await expect(page.getByText(new Intl.NumberFormat("es-PE").format(body.n_incluidos), { exact: true })).toBeVisible();
  }
  await page.getByLabel("Característica para comparar").selectOption("actividad");
  await expect(page.getByRole("table", { name: "P1 · Actividad CIIU (grupo)" })).toBeVisible();
  const dialog = page.getByRole("dialog", { name: "Detalles y evaluación del modelo" });
  await expect(dialog).toBeHidden();
  await page.getByRole("button", { name: "Detalles y evaluación del modelo" }).click();
  await expect(dialog.getByRole("region", { name: "Métricas de configuraciones" }).locator("tbody tr")).toHaveCount(11);
  await expect(dialog.getByText("Doble peso categórico", { exact: true })).toBeVisible();
  await dialog.getByRole("button", { name: "Cerrar" }).click();
  await expect(field).toHaveValue("2025");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
});

test("explica snapshot ausente sin inventar gráficos", async ({ page }) => {
  await page.route("**/smartretail/v1/perfiles/cohortes", route => route.fulfill({
    json: { estado: "artefacto_ausente", cohortes: [], fuente: "INEI · ENAHO", snapshot_id: null, advertencias: ["No está instalado el snapshot M4."] },
  }));
  await page.goto("/smartretail/perfiles");
  await expect(page.getByRole("alert")).toContainText("No está instalado el snapshot M4.");
  await expect(page.getByLabel("Cohorte ENAHO")).toHaveCount(0);
  await expect(page.getByRole("img", { name: /Centroides agregados/ })).toHaveCount(0);
});
