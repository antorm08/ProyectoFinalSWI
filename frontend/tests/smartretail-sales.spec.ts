import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const url = "http://localhost:8000/api/smartretail/v1/estimacion/ventas-referencia";

test("estima con ENAHO real y se abstiene sin soporte", async ({ page }) => {
  await page.goto("/smartretail/estimacion");
  const activity = page.getByRole("combobox", { name: "Actividad principal", exact: true });
  await expect(activity).toHaveValue("");
  await expect(activity).toHaveJSProperty("required", true);
  await expect(activity).toHaveAccessibleDescription(/No necesitas saber el código CIIU/);
  await page.getByRole("button", { name: "Rellenar con un ejemplo" }).click();
  for (const [label, option] of [
    ["Actividad principal", "4721"], ["Departamento", "15"], ["Lugar de venta", "10"],
    ["Registro del negocio", "3"], ["Cómo llevas las cuentas", "4"],
    ["Antigüedad en meses", "36"], ["Personas que trabajan", "1"], ["Meses activos en el último año", "12"],
  ]) await expect(page.getByLabel(label)).toHaveValue(option);
  const workers = page.getByLabel("Personas que trabajan");
  await expect(page.getByText("Referencia de ventas declaradas", { exact: true })).toHaveCount(0);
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
  const metrics = page.getByRole("region", { name: "Métricas del modelo y baselines" });
  await expect(metrics).toBeHidden();
  await workers.fill("20");
  await expect(workers).toHaveAccessibleDescription(/Mantén el dato real/);
  const unsupported = await submit();
  expect(unsupported.estado).toBe("sin_soporte");
  expect(unsupported.referencia_pen).toBeNull();
  await expect(page.getByText("No se devuelve una cifra para este perfil.")).toBeVisible();
  await expect(page.getByText(format.format(result.referencia_pen), { exact: true })).toHaveCount(0);
  const details = page.getByRole("button", { name: "Detalles y evaluación del modelo" });
  await details.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Detalles y evaluación del modelo" });
  const close = dialog.getByRole("button", { name: "Cerrar", exact: true });
  await expect(close).toBeFocused();
  await expect(metrics.locator("tbody tr")).toHaveCount(6);
  await expect(metrics.getByRole("rowheader").filter({ hasText: "Seleccionado" })).toHaveCount(1);
  expect(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("#sales-model").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(details).toBeFocused();
  await details.click();
  await close.click();
  await expect(dialog).toBeHidden();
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
