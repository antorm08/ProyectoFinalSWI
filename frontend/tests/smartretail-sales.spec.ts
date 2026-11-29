import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const url = "http://localhost:8000/api/smartretail/v1/estimacion/ventas-referencia";

test("estima con ENAHO real y se abstiene sin soporte", async ({ page }) => {
  await page.goto("/smartretail/estimacion");
  for (const [label, option] of [
    ["Actividad económica (CIIU)", "4721"], ["Departamento", "15"],
    ["Lugar de funcionamiento", "10"], ["Registro empresarial", "3"], ["Cómo lleva las cuentas", "4"],
  ]) await page.getByLabel(label, { exact: true }).selectOption(option);
  await page.getByLabel("Antigüedad (meses)").fill("36");
  const workers = page.getByLabel("Personas ocupadas", { exact: false });
  await workers.fill("1");
  await page.getByLabel("Meses de operación en los últimos 12").fill("12");
  const button = page.getByRole("button", { name: "Estimar referencia" });
  async function submit() {
    const pending = page.waitForResponse(r => r.url() === url && r.ok());
    await button.click();
    return (await pending).json();
  }
  const result = await submit();
  expect(result.estado).toBe("estimado");
  expect(result.referencia_pen).toBeGreaterThan(0);
  const format = new Intl.NumberFormat("es-PE", { style: "currency", currency: "PEN", maximumFractionDigits: 2 });
  await expect(page.getByText(format.format(result.referencia_pen), { exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Métricas del modelo y baselines" }).locator("tbody tr")).toHaveCount(6);
  await workers.fill("20");
  const unsupported = await submit();
  expect(unsupported.estado).toBe("sin_soporte");
  expect(unsupported.referencia_pen).toBeNull();
  await expect(page.getByText("No se devuelve una cifra para este perfil.")).toBeVisible();
  await expect(page.getByText(format.format(result.referencia_pen), { exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
});

test("no muestra un formulario con artefacto ausente", async ({ page }) => {
  await page.route("**/smartretail/v1/estimacion/catalogos", route => route.fulfill({
    json: { estado: "artefacto_ausente", campos: {}, rangos: {} },
  }));
  await page.goto("/smartretail/estimacion");
  await expect(page.getByRole("alert")).toContainText("El artefacto de estimación no está instalado");
  await expect(page.getByRole("button", { name: "Estimar referencia" })).toHaveCount(0);
});
