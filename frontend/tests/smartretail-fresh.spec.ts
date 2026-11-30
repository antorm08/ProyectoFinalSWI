import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { fileURLToPath } from "node:url";

const api = "http://localhost:8000/api/smartretail/v1/catalogo";
// Foto oficial de test de Grocery incluida como ejemplo (MIT); se puede sustituir con la variable de entorno.
const ejemplo = fileURLToPath(new URL("../public/ejemplos-frescos/manzana.jpg", import.meta.url));

test("carga una foto de Grocery, muestra la clasificación real y permite revisarla", async ({ page }) => {
  const file = process.env.SMARTRETAIL_GROCERY_SMOKE_IMAGE || ejemplo;
  await page.goto("/smartretail/catalogacion");
  await page.getByLabel("Seleccionar fotografía").setInputFiles(file);
  await expect(page.getByRole("img", { name: /Vista previa/ })).toBeVisible();
  const response = page.waitForResponse(res => res.url() === `${api}/clasificar` && res.ok());
  await page.getByRole("button", { name: "Clasificar fotografía" }).click();
  const result = await (await response).json();
  expect(result.top_k).toHaveLength(3);
  const format = new Intl.NumberFormat("es-PE", { style: "percent", maximumFractionDigits: 1 });
  const list = page.locator("ol").filter({ hasText: result.top_k[0].etiqueta_es });
  await expect(list.locator("li").first()).toContainText(format.format(result.top_k[0].puntuacion));
  await expect(page.getByText(result.estado === "revisar" ? "Revisión manual" : "Categoría sugerida", { exact: true })).toBeVisible();
  await page.getByLabel("Elegir otra categoría (solo esta pantalla)").selectOption("pera");
  await expect(page.getByText(/Elección local: Pera/)).toBeVisible();
  await page.getByRole("button", { name: "Rechazar resultado" }).click();
  await expect(page.getByText(/Resultado rechazado/)).toBeVisible();
  const dialog = page.getByRole("dialog", { name: "Detalles y evaluación del modelo" });
  await expect(dialog).toBeHidden();
  await page.getByRole("button", { name: "Detalles y evaluación del modelo" }).click();
  await expect(dialog.getByRole("region", { name: "Matriz de confusión de frescos" }).locator("tbody tr")).toHaveCount(8);
  await dialog.getByLabel("Partición de evaluación").selectOption("validacion");
  await expect(dialog.getByLabel("Partición de evaluación")).toHaveValue("validacion");
  await dialog.getByRole("button", { name: "Cerrar" }).click();
  await expect(page.getByText(/Resultado rechazado/)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
});

test("clasifica una foto de ejemplo con un solo clic", async ({ page }) => {
  await page.goto("/smartretail/catalogacion");
  const response = page.waitForResponse(res => res.url() === `${api}/clasificar` && res.ok());
  await page.getByRole("button", { name: "Probar con el ejemplo: Tomate" }).click();
  const result = await (await response).json();
  expect(result.estado).toBe("sugerencia");
  expect(result.top_k[0].clase_id).toBe("tomate");
  await expect(page.getByRole("img", { name: /Vista previa/ })).toBeVisible();
  await expect(page.getByText("Categoría sugerida", { exact: true })).toBeVisible();
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
});

test("rechaza los bytes corruptos y explica un modelo no instalado", async ({ page }) => {
  await page.goto("/smartretail/catalogacion");
  await page.getByLabel("Seleccionar fotografía").setInputFiles({
    name: "corrupta.jpg", mimeType: "image/jpeg", buffer: Buffer.from("not a jpeg"),
  });
  await page.getByRole("button", { name: "Clasificar fotografía" }).click();
  await expect(page.getByRole("alert")).toContainText("corrupta");
  await page.route("**/smartretail/v1/catalogo/modelo", route => route.fulfill({
    json: { estado: "artefacto_ausente", categorias: [], advertencias: ["El modelo de frescos no está instalado."] },
  }));
  await page.reload();
  await expect(page.getByRole("alert")).toContainText("El modelo de frescos no está instalado.");
  await expect(page.getByLabel("Seleccionar fotografía")).toHaveCount(0);
});
