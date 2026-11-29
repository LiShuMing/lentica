// Playwright CLI run-code body. Open the isolated seeded search page first.
async page => {
  const scope = name => page.getByRole("button", {name, exact: true});
  const url = new URL(page.url());
  await page.goto(url.origin);
  const query = page.getByRole("searchbox");
  await query.fill("NEEDLE-FOLIO-27");
  await query.press("Enter");
  const secondPage = page.getByRole("button", {name: "第 2 页"}).first();
  await secondPage.waitFor();

  let release, started, finished;
  const held = new Promise(resolve => { release = resolve; });
  const received = new Promise(resolve => { started = resolve; });
  const returned = new Promise(resolve => { finished = resolve; });
  const endpoint = "**/api/v2/search";
  await page.route(endpoint, async route => {
    if (route.request().postDataJSON().asset_types.join() !== "photo") {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    started();
    await held;
    await route.fulfill({response});
    finished();
  });
  try {
    await scope("照片").click();
    await received;
    await scope("文档").click();
    await secondPage.waitFor();
    release();
    await returned;
    await page.waitForLoadState("networkidle");
    const kinds = await page.locator(".kind").allTextContents();
    if (!kinds.length || kinds.some(kind => kind !== "文档")) throw Error("Late photo response replaced documents");
  } finally {
    release();
    await page.unroute(endpoint);
  }

  await secondPage.click();
  const preview = page.getByRole("img", {name: "第 2 页原文"});
  const digest = await preview.evaluate(async img => {
    await img.decode();
    const bytes = await (await fetch(img.src)).arrayBuffer();
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, "0")).join("");
  });
  await page.keyboard.press("Escape");
  if (!await secondPage.evaluate(button => button === document.activeElement)) throw Error("Citation lost focus");
  return {page: 2, renderedSha256: digest};
}
