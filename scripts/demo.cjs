// Run after trajectory.py. Requires sharp 0.34+ when regenerating assets.
const fs = require("node:fs");
const sharp = require("sharp");
const path = require("node:path");
const dir = path.join(__dirname, "..", "site");
const steps = JSON.parse(
  fs
    .readFileSync(path.join(dir, "replay.js"), "utf8")
    .split("const replay = ")[1]
    .trim()
    .slice(0, -1),
);
const escapeText = (s) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const width = 1100,
  height = 462;
function frame(active, t) {
  const [title, , lines] = steps[active];
  const visible = Math.min(lines.length, 1 + Math.floor((t * lines.length) / 9));
  const rail = steps
    .map(
      ([name], i) => `
    <rect x="28" y="${103 + i * 50}" width="284" height="42" rx="6" fill="${active === i ? "#383934" : "#20211f"}"/>
    <text x="43" y="${131 + i * 50}" fill="${active === i ? "#ff8a5a" : "#8a8d84"}">0${i + 1}</text>
    <text x="86" y="${131 + i * 50}" font-family="Helvetica,Arial,sans-serif" fill="${active === i ? "white" : "#babcb4"}">${name}</text>`,
    )
    .join("");
  const content = lines
    .slice(0, visible)
    .map((line, i) => {
      const color = line.startsWith("+")
        ? "#a6e99b"
        : line.startsWith("-")
          ? "#ff9990"
          : line.startsWith("$")
            ? "#ff9766"
            : line.startsWith("#")
              ? "#adb4a6"
              : "#faf9f3";
      return `<text x="376" y="${174 + i * 35}" fill="${color}" xml:space="preserve">${escapeText(line)}</text>`;
    })
    .join("");
  return Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" font-size="18" font-family="Menlo,monospace">
  <rect width="1100" height="462" fill="#20211f"/>
  <path stroke="#444540" d="M0 76H1100M340 76V462"/>
  <circle cx="40" cy="38" r="7" fill="#ff7641"/>
  <text x="65" y="45" fill="#f9f8f1">RSI-Infra  /  Native RMSNorm</text>
  <text x="1065" y="45" text-anchor="end" fill="#bdbfb6">CPU · TRACE REPLAY</text>
  ${rail}
  <text x="376" y="123" fill="#ff925c" font-size="17" letter-spacing="1">0${active + 1} / 06    ${title.toUpperCase()}</text>
  ${content}
  <rect x="0" y="457" width="${Math.floor((1100 * (active * 15 + t + 1)) / 90)}" height="5" fill="#ff5b21"/>
  </svg>`);
}
(async () => {
  const pages = [];
  for (let i = 0; i < steps.length; i++)
    for (let t = 0; t < 15; t++) {
      pages.push(await sharp(frame(i, t)).removeAlpha().raw().toBuffer());
    }
  await sharp(Buffer.concat(pages), {
    raw: { width, height: height * pages.length, channels: 3, pageHeight: height },
  })
    .gif({ loop: 0, delay: Array(pages.length).fill(350), colours: 96, dither: 0 })
    .toFile(path.join(dir, "assets", "demo.gif"));
})();
