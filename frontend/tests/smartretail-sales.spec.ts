import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const url = "http://localhost:8000/api/smartretail/v1/estimacion/ventas-referencia";
const format = new Intl.NumberFormat("es-PE", {
  style: "currency", currency: "PEN", minimumFractionDigits: 2, maximumFractionDigits: 2,
});
type ResultTrace = {
  frames: { shown: string; announced: string }[];
  visibleFrames: { shown: string; timestamp: number }[];
  scrolls: (ScrollBehavior | undefined)[];
};

async function observeResult(page: Page) {
  await page.addInitScript(() => {
    const trace: ResultTrace = { frames: [], visibleFrames: [], scrolls: [] };
    Object.assign(window, { salesTrace: trace });
    const nativeScroll = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (options) {
      if (this.id === "sales-query-result" && typeof options === "object") trace.scrolls.push(options.behavior);
      nativeScroll.call(this, options);
    };
    new MutationObserver(() => {
      const section = document.querySelector("#sales-query-result");
      const shown = section?.querySelector('[data-testid="sales-animated-amount"]')?.textContent;
      const announced = section?.querySelector('[role="status"]')?.textContent;
      if (shown && announced && trace.frames.at(-1)?.shown !== shown) trace.frames.push({ shown, announced });
    }).observe(document, { subtree: true, childList: true, characterData: true });
    const sampleVisible = (timestamp: number) => {
      const panel = document.querySelector('[data-testid="sales-result-content"]');
      const amount = panel?.querySelector('[data-testid="sales-animated-amount"]');
      const shown = amount?.textContent;
      if (panel && amount && shown && trace.visibleFrames.at(-1)?.shown !== shown) {
        const rect = amount.getBoundingClientRect();
        const visibleHeight = Math.min(rect.bottom, innerHeight) - Math.max(rect.top, 0);
        if (visibleHeight >= rect.height * 0.98 && Number(getComputedStyle(panel).opacity) >= 0.98) {
          trace.visibleFrames.push({ shown, timestamp });
        }
      }
      requestAnimationFrame(sampleVisible);
    };
    requestAnimationFrame(sampleVisible);
  });
}

const readTrace = (page: Page) => page.evaluate(() => (window as Window & { salesTrace: ResultTrace }).salesTrace);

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
  await expect(page.getByRole("region", { name: "Resultado de tu consulta" })).toContainText("Todavía no hay una referencia");
  const button = page.getByRole("button", { name: "Estimar referencia" });
  async function submit() {
    const pending = page.waitForResponse(r => r.url() === url && r.ok());
    await button.click();
    return (await pending).json();
  }
  const result = await submit();
  expect(result.estado).toBe("estimado");
  expect(result.referencia_pen).toBeGreaterThan(0);
  await expect(page.getByTestId("sales-animated-amount")).toHaveText(format.format(result.referencia_pen));
  const metrics = page.getByRole("region", { name: "Métricas del modelo y baselines" });
  await expect(metrics).toBeHidden();
  await workers.fill("20");
  await expect(workers).toHaveAccessibleDescription(/Mantén el dato real/);
  const unsupported = await submit();
  expect(unsupported.estado).toBe("sin_soporte");
  expect(unsupported.referencia_pen).toBeNull();
  await expect(page.getByText("No se devuelve una cifra para este perfil.")).toBeVisible();
  await expect(page.getByTestId("sales-animated-amount")).toHaveCount(0);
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

test("muestra cero, un importe intermedio y el total incluso al repetir la consulta", async ({ page }, info) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await observeResult(page);
  const requests: string[] = [];
  page.on("request", request => { if (request.url() === url && request.method() === "POST") requests.push(request.url()); });
  await page.goto("/smartretail/estimacion");
  await page.getByRole("button", { name: "Rellenar con un ejemplo" }).click();
  const section = page.getByRole("region", { name: "Resultado de tu consulta" });
  const counter = section.getByTestId("sales-animated-amount");
  let previousAmount = 0;

  expect(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches)).toBe(false);
  const button = page.getByRole("button", { name: "Estimar referencia" });
  for (const [index, months] of ["36", "96", null].entries()) {
    if (months !== null) await page.getByLabel("Antigüedad en meses").fill(months);
    // Put the submit button at the bottom of the viewport, as when submitting by hand.
    await button.evaluate(element => element.scrollIntoView({ block: "end", behavior: "instant" }));
    const before = await readTrace(page);
    const response = page.waitForResponse(r => r.url() === url && r.ok());
    await button.click();
    const result = await (await response).json();
    expect(result.estado).toBe("estimado");
    if (months === null) expect(result.referencia_pen).toBe(previousAmount);
    else expect(result.referencia_pen).not.toBe(previousAmount);
    previousAmount = result.referencia_pen;
    const final = format.format(result.referencia_pen);
    await expect(counter).toHaveText(final);
    await expect(counter).toHaveAttribute("aria-hidden", "true");
    await expect(section.getByRole("status")).toHaveText(`Referencia mensual de ventas: ${final}`);
    await expect.poll(async () => (await readTrace(page)).visibleFrames
      .slice(before.visibleFrames.length).at(-1)?.shown).toBe(final);
    const trace = await readTrace(page);
    const frames = trace.frames.slice(before.frames.length);
    expect(frames[0]?.shown).toBe(format.format(0));
    expect(frames.at(-1)?.shown).toBe(final);
    expect(frames.every(frame => /\.\d{2}$/.test(frame.shown) && frame.announced === `Referencia mensual de ventas: ${final}`)).toBeTruthy();
    const visible = trace.visibleFrames.slice(before.visibleFrames.length);
    expect(visible[0]?.shown).toBe(format.format(0));
    const halfway = visible.find(frame => frame.timestamp - visible[0].timestamp >= 500);
    const middle = Number(halfway?.shown.replace(/[^\d.]/g, ""));
    expect(middle).toBeGreaterThan(result.referencia_pen * 0.5);
    expect(middle).toBeLessThan(result.referencia_pen * 0.9);
    const elapsed = visible.at(-1)!.timestamp - visible[0].timestamp;
    expect(elapsed).toBeGreaterThanOrEqual(950);
    expect(elapsed).toBeLessThan(1500);
    expect(trace.scrolls).toEqual(Array(index + 1).fill("smooth"));
  }

  expect(requests).toHaveLength(3);
  await expect(section).toContainText("INEI · ENAHO · 2024");
  await expect(section).toContainText("Mes anterior a la encuesta");
  await expect(section).toContainText("Ridge en log1p");
  await expect(section).toContainText("100 o más");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  expect((await new AxeBuilder({ page }).include("#sales-query-result").withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations).toEqual([]);
  if (info.project.name === "desktop" || info.project.name === "mobile") {
    const path = info.outputPath(`resultado-m1-${info.project.name}.png`);
    await section.screenshot({ path });
    await info.attach("Resultado M1", { path, contentType: "image/png" });
  }
});

test("distingue carga y error, y anima el contador con movimiento reducido", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await observeResult(page);
  const requests: string[] = [];
  page.on("request", request => { if (request.url() === url && request.method() === "POST") requests.push(request.url()); });
  let release = () => {};
  const pendingError = new Promise<void>(resolve => { release = resolve; });
  await page.route(url, async route => {
    await pendingError;
    await route.fulfill({ status: 503, json: { detail: { mensaje: "No se pudo calcular la referencia." } } });
  });
  await page.goto("/smartretail/estimacion");
  await page.getByRole("button", { name: "Rellenar con un ejemplo" }).click();
  const section = page.getByRole("region", { name: "Resultado de tu consulta" });
  const button = page.getByRole("button", { name: "Estimar referencia" });
  await button.click();
  await expect(section.getByText("Consultando la referencia ENAHO…")).toBeVisible();
  release();
  await expect(section.getByRole("alert")).toContainText("No se pudo calcular la referencia.");
  await expect(section.getByTestId("sales-animated-amount")).toHaveCount(0);
  expect((await readTrace(page)).scrolls).toEqual([]);

  await page.unroute(url);
  const before = await readTrace(page);
  const response = page.waitForResponse(r => r.url() === url && r.ok());
  await button.click();
  const otherControl = page.getByLabel("Antigüedad en meses");
  const result = await (await response).json();
  const final = format.format(result.referencia_pen);
  await expect(section.getByTestId("sales-animated-amount")).toHaveText(final);
  await expect.poll(async () => (await readTrace(page)).visibleFrames
    .slice(before.visibleFrames.length).at(-1)?.shown).toBe(final);
  const trace = await readTrace(page);
  const frames = trace.frames.slice(before.frames.length);
  expect(frames[0]?.shown).toBe(format.format(0));
  expect(frames.at(-1)?.shown).toBe(final);
  expect(frames.every(frame => /\.\d{2}$/.test(frame.shown))).toBeTruthy();
  const visible = trace.visibleFrames.slice(before.visibleFrames.length);
  expect(visible[0]?.shown).toBe(format.format(0));
  const halfway = visible.find(frame => frame.timestamp - visible[0].timestamp >= 500);
  const middle = Number(halfway?.shown.replace(/[^\d.]/g, ""));
  expect(middle).toBeGreaterThan(result.referencia_pen * 0.5);
  expect(middle).toBeLessThan(result.referencia_pen * 0.9);
  const elapsed = visible.at(-1)!.timestamp - visible[0].timestamp;
  expect(elapsed).toBeGreaterThanOrEqual(950);
  expect(elapsed).toBeLessThan(1500);
  await otherControl.focus();
  await expect(otherControl).toBeFocused();
  await expect(section.getByRole("alert")).toHaveCount(0);
  const emphasis = await section.getByTestId("sales-animated-amount").evaluate(element => {
    const style = getComputedStyle(element);
    const animation = element.getAnimations()[0];
    return {
      animationName: style.animationName,
      animationDuration: style.animationDuration,
      keyframes: animation?.effect?.getKeyframes().map(frame => Object.keys(frame).filter(key => key !== "composite")),
    };
  });
  expect(emphasis.animationName).toBe("sales-amount-emphasis");
  expect(emphasis.animationDuration).toBe("0.45s");
  expect(emphasis.keyframes?.every(properties => properties.includes("color") && !properties.includes("transform"))).toBeTruthy();
  expect(await readTrace(page)).toMatchObject({
    scrolls: ["instant"],
  });
  expect(requests).toHaveLength(2);
});

test("no muestra un formulario con artefacto ausente", async ({ page }) => {
  await page.route("**/smartretail/v1/estimacion/catalogos", route => route.fulfill({
    json: { estado: "artefacto_ausente", campos: {}, rangos: {} },
  }));
  await page.goto("/smartretail/estimacion");
  await expect(page.getByRole("alert")).toContainText("El artefacto de estimación no está instalado");
  await expect(page.getByRole("button", { name: "Estimar referencia" })).toHaveCount(0);
});
