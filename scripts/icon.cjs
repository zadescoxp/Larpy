const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const { chromium } = require("playwright-core");
const fs = require("fs");
fs.mkdirSync("build", { recursive: true });
require("esbuild").buildSync({
  entryPoints: ["ui/cat.jsx"],
  outfile: "build/cat.cjs",
  format: "cjs",
  platform: "node",
});
const { Cat } = require("../build/cat.cjs");
const svg = renderToStaticMarkup(
  React.createElement(Cat, { art: true }),
).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ');
fs.writeFileSync("ui/larpy.svg", svg);
async function render() {
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage();
  fs.mkdirSync("build/Larpy.iconset", { recursive: true });
  await page.setContent(
    "<style>body{margin:0}main{position:absolute;inset:9%;background:linear-gradient(145deg,#24272f,#0b0b0e);border-radius:23%;display:grid;place-items:center;box-shadow:0 2vw 4vw #0004,inset 0 .4vw 1vw #ffffff24}svg{width:94%;transform:translateX(-2%)}</style><main>" +
      svg +
      "</main>",
  );
  for (const sz of [16, 32, 128, 256, 512])
    for (const scale of [1, 2]) {
      await page.setViewportSize({ width: sz * scale, height: sz * scale });
      await page.screenshot({
        path:
          "build/Larpy.iconset/icon_" +
          sz +
          "x" +
          sz +
          (scale === 2 ? "@2x" : "") +
          ".png",
        omitBackground: true,
      });
    }
  await browser.close();
}
render();
