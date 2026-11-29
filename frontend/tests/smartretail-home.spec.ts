import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const api = "http://localhost:8000/api/smartretail/v1";
const links = [
  ["Estimación comercial", "/smartretail/estimacion"],
  ["Pronóstico del mercado", "/smartretail/mercado"],
  ["Catalogación inteligente", "/smartretail/catalogacion"],
  ["Perfiles empresariales", "/smartretail/perfiles"],
  ["Asistente documental", "/smartretail/documentos"],
] as const;

test("inicio, entradas a los cinco módulos y navegación activa", async ({ page }, info) => {
  const historicalRequests: string[] = [];
  page.on("request", request => {
    if (request.url().endsWith("/api/health")) historicalRequests.push(request.url());
  });
  const home = page.getByRole("heading", { name: "SmartRetail Perú", level: 1 });
  await page.goto("/");
  await expect(home).toBeVisible();
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Saltar al contenido" });
  await expect(skip).toBeFocused();
  await expect(skip).toHaveCSS("outline-style", "solid");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  await page.goto("/smartretail");
  await expect(page).toHaveURL(/\/$/);
  await expect(home).toBeVisible();
  const mobile = page.getByRole("button", { name: "Abrir navegación" });
  const navigation = page.getByRole("navigation", { name: "Navegación principal" });
  const current = navigation.locator('[aria-current="page"]');
  if (await mobile.isVisible()) {
    await mobile.focus();
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog", { name: "Navegación de SmartRetail Perú" });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Cerrar" })).toBeFocused();
    await expect(current).toHaveText("Inicio");
    expect((await new AxeBuilder({ page }).include("dialog").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
    await page.keyboard.press("Escape");
    await expect(dialog).toBeHidden();
    await expect(mobile).toBeFocused();
  } else {
    await expect(current).toHaveText("Inicio");
  }
  for (const [name, path] of links) {
    await page.getByRole("link", { name: `Abrir ${name}`, exact: true }).click();
    await expect(page).toHaveURL(path);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    if (await mobile.isVisible()) await mobile.click();
    await expect(navigation.getByRole("link")).toHaveCount(6);
    await expect(current).toHaveText(name);
    await navigation.getByRole("link", { name: "Inicio", exact: true }).click();
    await expect(home).toBeVisible();
    await expect(page.getByRole("main")).toBeFocused();
  }
  expect(historicalRequests).toEqual([]);
  await expect(page.getByRole("img", { name: /Evolución comercial/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations).toEqual([]);
  await page.screenshot({ path: info.outputPath("inicio.png"), fullPage: true });
  await info.attach("Inicio SmartRetail", { path: info.outputPath("inicio.png"), contentType: "image/png" });
});

test("indicadores, unidades, cortes y valores coinciden con la API real", async ({ page, request }) => {
  const state = await request.get(`${api}/estado`);
  expect(state.ok()).toBeTruthy();
  const status = await state.json();
  expect(Object.values(status.modulos).map(m => (m as { estado: string }).estado)).toEqual(Array(5).fill("disponible"));
  await page.goto("/");
  const selector = page.getByLabel("Indicador comercial");
  const format = new Intl.NumberFormat("es-PE", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  for (const indicator of status.indicadores) {
    await selector.selectOption(indicator.id);
    const response = await request.get(`${api}/mercado/pronostico?indicador=${indicator.id}&horizonte_meses=3&historico_meses=12`);
    expect(response.ok()).toBeTruthy();
    const data = await response.json();
    const last = data.serie[11];
    await expect(page.getByTestId("market-last")).toContainText(format.format(last.valor));
    await expect(page.getByTestId("market-last")).toContainText(last.mes);
    await expect(page.getByTestId("market-last").getByRole("link", { name: data.meta.fuentes[0].institucion })).toHaveAttribute("href", data.meta.fuentes[0].url);
    await expect(page.locator('.recharts-line-curve[stroke-dasharray="6 4"]')).toBeVisible();
    await page.getByText("Ver valores del gráfico").click();
    const rows = page.getByRole("table").locator("tbody tr");
    await expect(rows.filter({ hasText: "Observado" })).toHaveCount(12);
    await expect(rows.filter({ hasText: "Pronóstico" })).toHaveCount(3);
    await expect(rows.last()).toContainText(format.format(data.serie.at(-1).valor));
    await page.getByText("Ver valores del gráfico").click();
  }
});

test("errores de estado y pronóstico permiten reintentar sin bloquear otros módulos", async ({ page }) => {
  const status = "**/api/smartretail/v1/estado";
  const forecast = "**/api/smartretail/v1/mercado/pronostico?**";
  await page.route(status, route => route.abort());
  await page.route(forecast, route => route.fulfill({
    status: 503,
    json: { detail: { codigo: "snapshot_invalido", mensaje: "El snapshot no supera la comprobación." } },
  }));
  await page.goto("/");
  const error = page.getByRole("alert");
  await expect(error).toContainText("No se pudo conectar");
  await expect(page.getByText("Estado no confirmado")).toHaveCount(5);
  expect((await new AxeBuilder({ page }).include("main").withTags(["wcag2a", "wcag2aa"]).analyze()).violations).toEqual([]);
  await page.unroute(status);
  await error.getByRole("button", { name: "Reintentar" }).focus();
  await page.keyboard.press("Enter");
  await expect(error).toContainText("El snapshot no supera la comprobación.");
  await expect(page.getByTestId("market-last")).toHaveCount(0);
  await page.getByRole("link", { name: "Abrir Asistente documental" }).click();
  await expect(page).toHaveURL("/smartretail/documentos");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
});

test("una serie dañada conserva su identidad y BCRP exige selección explícita", async ({ page }) => {
  await page.route("**/api/smartretail/v1/estado", async route => {
    const response = await route.fetch();
    const data = await response.json();
    const produce = data.indicadores.find((i: { id: string }) => i.id === "produce_ciiu_4711");
    produce.disponible = false;
    produce.motivo = "snapshot_invalido";
    data.modulos.M2.estado = "parcial";
    await route.fulfill({ response, json: data });
  });
  await page.goto("/");
  const selector = page.getByLabel("Indicador comercial");
  await expect(selector).toHaveValue("produce_ciiu_4711");
  await expect(page.getByText("Serie no disponible", { exact: true })).toBeVisible();
  await expect(page.getByText(/PRODUCE: Artefacto inválido o incompatible/)).toBeVisible();
  await expect(page.getByTestId("market-last")).toHaveCount(0);
  await selector.selectOption("bcrp_pn01767am");
  await expect(page.getByTestId("market-last")).toContainText("Puntos de índice");
});
