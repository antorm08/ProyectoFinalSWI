import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const api = "http://localhost:8000/api/smartretail/v1/documentos";

test("resume texto libre sin citas documentales, incluso sin corpus", async ({ page }) => {
  await page.route("**/api/smartretail/v1/documentos", route => route.fulfill({
    json: { disponible: false, motivo: "corpus_ausente", snapshot_id: null, documentos: [] },
  }));
  await page.goto("/smartretail/documentos");
  await page.getByLabel("Modalidad").selectOption("oficial");
  await expect(page.getByRole("alert")).toContainText("El corpus oficial no está instalado.");
  await page.getByLabel("Modalidad").selectOption("texto");
  await expect(page.getByLabel("Técnica de resumen")).toHaveValue("textrank_mmr");
  await page.getByLabel("Texto en español").fill(
    "La Sra. Ramos anotó una variación de 6,79% el 18/09/2026. El informe distingue ventas nominales de puntos de índice.",
  );
  await page.getByLabel("Longitud del resumen").selectOption("1");
  const outgoing = page.waitForResponse(response => response.url() === `${api}/resumir` && response.ok());
  await page.getByRole("button", { name: "Generar resumen" }).click();
  const body = await (await outgoing).json();
  expect(body.tecnica).toBe("textrank_mmr");
  expect(body.documento).toBeNull();
  expect(body.citas[0].pagina).toBeNull();
  await expect(page.getByText(body.resumen, { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Palabras originales")).toBeVisible();
  await expect(page.getByRole("link", { name: /Página PDF/ })).toHaveCount(0);
});

test("consulta ambos boletines y muestra citas ancladas a páginas reales", async ({ page }) => {
  await page.goto("/smartretail/documentos");
  await page.getByLabel("Modalidad").selectOption("oficial");
  await page.getByLabel("Técnica de resumen").selectOption("lead_k");
  for (const [id, section, pageNumber, sample] of [
    ["inei-servicios-2026-09", "ramas", 2, "4,22%"],
    ["produce-boletin-2026-01", "coyuntura", 4, "9.5%"],
  ] as const) {
    await page.getByLabel("Documento oficial").selectOption(id);
    await page.getByLabel("Sección").selectOption(section);
    await page.getByLabel("Longitud del resumen").selectOption("1");
    const outgoing = page.waitForResponse(response => response.url() === `${api}/resumir` && response.ok());
    await page.getByRole("button", { name: "Generar resumen" }).click();
    const body = await (await outgoing).json();
    expect(body.tecnica).toBe("lead_k");
    expect(body.citas[0].texto).toContain(sample);
    expect(body.citas[0].pagina).toBe(pageNumber);
    await expect(page.getByText(body.resumen, { exact: true }).first()).toBeVisible();
    await expect(page.getByRole("link", { name: `Página PDF ${pageNumber}` })).toHaveAttribute("href", `${body.documento.url}#page=${pageNumber}`);
  }
  await expect(page.getByText("(folio impreso 3)")).toBeVisible();
  const dialog = page.getByRole("dialog", { name: "Técnica y evaluación" });
  await expect(dialog).toBeHidden();
  await page.getByRole("button", { name: "Técnica y evaluación" }).click();
  await expect(dialog.getByRole("region", { name: "Comparación de técnicas" }).locator("tbody tr")).toHaveCount(3);
  await dialog.getByRole("button", { name: "Cerrar" }).click();
  await expect(page.getByText("(folio impreso 3)")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
});
