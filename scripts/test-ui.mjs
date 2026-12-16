import { chromium } from "playwright-core";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import { readFileSync, mkdirSync } from "node:fs";
mkdirSync("build", { recursive: true });
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1210, height: 758 },
  });
  const errors = [];
  page.on("pageerror", (e) => {
    console.log(e);
    errors.push(e);
  });
  page.on("console", (m) => {
    if (m.type() === "error") console.log(m.text());
  });
  page.setDefaultTimeout(3500);
  const models = process.env.LARPY_MODELS_JSON
    ? JSON.parse(readFileSync(process.env.LARPY_MODELS_JSON))
    : [{ name: "llama3.2:3b", chat: true, source: "Ollama", path: "test" }];
  await page.addInitScript((models) => {
    let events = [];
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: async (s) => (window.copied = s) },
    });
    window.pywebview = {
      api: {
        load: async () => ({
          state: {},
          hardware: { chip: "Apple M4", memory: "16 GB unified memory" },
          models,
        }),
        save: async (d) => (window.stored = d),
        models: async () => models,
        start: async (task) => {
          events =
            task === "chat"
              ? [
                  {
                    text: "Here's an iterative solution in Python. <img src=x onerror=alert(1)>\n\n```python\ndef reverse_list(head):\n    previous = None\n    while head is not None:\n        next_node = head.next\n        head.next = previous\n        previous = head\n        head = next_node\n    return previous\n```",
                  },
                  {
                    done: true,
                    stats: {
                      tps: 21, tokens: 4, first: 0.23,
                      backend: "Larpy Metal MTP", peak: 2800000000,
                      accepted: 1, proposed: 2,
                      metal: { device: "Apple M4", cache_mib: 64, calibrated: true, stride: 8 },
                    },
                  },
                ]
              : [
                  { measured: "Balanced", tps: 22, first: 0.17 },
                  { measured: "Low memory", tps: 20, first: 0.2 },
                  { done: true },
                ];
        },
        poll: async () => events.splice(0),
      },
    };
  }, models);
  await page.goto(pathToFileURL(resolve("larpy/ui/index.html")).href);
  const btn = (name) => page.getByRole("button", { name, exact: true });
  await btn("Write code").waitFor();
  await page.waitForTimeout(900);
  await page.screenshot({ path: "build/home.png" });
  await page
    .getByRole("textbox")
    .fill("anyways what is the code for reversing a linked list ?");
  await page.keyboard.press("Enter");
  await page.getByText(/21 tok/).waitFor();
  await page.getByText(/21 tok/).click();
  await page.getByText(/Apple M4 · 64 MiB idle cache limit · dispatch every 8 layers/).waitFor();
  await page.getByText(/21 tok/).click();
  assert.equal(await page.locator(".markdown img").count(), 0);
  assert.ok((await page.locator(".hljs-keyword").count()) > 1);
  await page.waitForTimeout(430);
  await page.screenshot({
    path: "build/code.png",
    style: ".messageFooter details{display:none!important}",
  });
  await btn("Copy code").click();
  assert.equal(
    await page.evaluate(() => window.copied),
    await page.locator(".snippet code").textContent(),
  );
  await btn("Reversing a linked list").hover();
  await btn("Rename chat").click();
  await page.getByLabel("Chat title").fill("Algorithms in Python");
  await btn("Save").click();
  await btn("Algorithms in Python").waitFor();
  await page.waitForFunction(() => window.stored.sessions[0].customTitle);
  await btn("New chat").click();
  await btn("Search chats").click();
  await page.locator("input.search").fill("Algorithms");
  await page
    .getByText(/Algorithms in Python/)
    .last()
    .click();
  await page.getByText(/21 tok/).waitFor();
  await page.getByRole("textbox").fill("More examples");
  await page.keyboard.press("Enter");
  await page.waitForFunction(
    () => window.stored.sessions[0].messages.length === 4,
  );
  assert.equal(
    await page.evaluate(() => window.stored.sessions[0].title),
    "Algorithms in Python",
  );
  await btn("Algorithms in Python").hover();
  await btn("Rename chat").click();
  await btn("Use automatic title").click();
  await btn("Reversing a linked list").waitFor();
  await btn("Models").click();
  await page.waitForTimeout(360);
  await page.screenshot({ path: "build/models.png" });
  await btn("Close").click();
  await btn("Benchmarks").click();
  await btn("Run benchmark").click();
  await btn("Use profile").last().click();
  await btn("Low memory").waitFor();
  await btn("New chat").click();
  await page.setViewportSize({ width: 680, height: 510 });
  await page.waitForTimeout(700);
  await page.screenshot({ path: "build/small.png" });
  assert.equal(errors.length, 0);
  console.log("Desktop interface smoke checks passed.");
} finally {
  await browser.close();
}
