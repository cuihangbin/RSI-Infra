// Generate the recursive loop illustration and the GitHub header with Node.js.
import { writeFileSync } from "node:fs";
const assets = new URL("../site/assets/", import.meta.url);
const { sin, cos, PI, hypot } = Math;
const TAU = 2 * PI;
const norm = (a) => a.map((x) => x / hypot(...a));
const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x];
function center(t) {
  let x = sin(t) + 2 * sin(2 * t),
    y = cos(t) - 2 * cos(2 * t),
    z = -sin(3 * t) * 1.18;
  return [x * 0.959 + y * 0.282, x * 0.282 - y * 0.959, z];
}
function point(t, v) {
  const p = center(t);
  const d = norm(center(t + 0.00001).map((x, i) => x - p[i]));
  const u = norm(cross(d, [0, 0, 1])),
    w = cross(u, d);
  const r = 0.71 + 0.063 * cos(3 * t + 1);
  return p.map((x, i) => x + r * (cos(v) * u[i] + sin(v) * w[i]));
}
function ring(t) {
  let seg = [],
    z = center(t)[2];
  for (let k = 0; k < 60; k++) seg.push(point(t, (TAU * k) / 60));
  const xy = seg.map(([x, y]) => [(300 + x * 76).toFixed(1), (281 + y * 76).toFixed(1)]);
  const d = "M" + xy.map((p) => p.join(",")).join(" ") + "Z";
  const darkness = (1.2 - z) / 2.4;
  const c = [255, 90, 19].map((a, i) =>
    Math.round(a - (i === 0 ? 120 : i === 1 ? 60 : 12) * darkness ** 1.5),
  );
  const edge = [255, 202, 132].map((a, i) => Math.round(a - [12, 100, 88][i] * darkness));
  return {
    z,
    path:
      '<path d="' + d + '" fill="rgb(' + c + ')" stroke="rgb(' + edge + ')" stroke-width="1.25"/>',
  };
}
const rings = Array.from({ length: 310 }, (_, i) => ring((TAU * i) / 310)).sort(
  (a, b) => a.z - b.z,
);
const loop = rings.map((r) => r.path).join("\n");
const svg = (w, h, body) =>
  `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>\n`;
writeFileSync(new URL("loop.svg", assets), svg(600, 600, loop));
const coords = Array.from({ length: 181 }, (_, i) =>
  center((TAU * i) / 180)
    .slice(0, 2)
    .map((n, j) => ((j ? 30.4 : 32) + n * 8).toFixed(1))
    .join(","),
);
const line = (points) =>
  `<path d="M${points.join(" ")}" stroke="#fb501a" stroke-linecap="butt" stroke-width="10"/><path d="M${points.join(" ")}" stroke="#fffdf8" stroke-width="5.5"/>`;
const mark = `<rect width="64" height="64" rx="14" fill="#fb501a"/><g stroke-linecap="round" stroke-linejoin="round">${line(coords)}${[52, 112, 172].map((i) => line(coords.slice(i - 5, i + 6))).join("")}</g>`;
writeFileSync(
  new URL("mark.svg", assets),
  svg(64, 64, '<title>RSI-Infra</title><g fill="none">' + mark + "</g>"),
);
const grid = Array.from(
  { length: 25 },
  (_, i) => `<path d="M${i * 48} 0v384M0 ${i * 48}h1200"/>`,
).join("");
const banner = svg(
  1200,
  384,
  `
<rect width="1200" height="384" fill="#f8f7f2"/>
<g stroke="#e9e7de">${grid}</g>
<g fill="none" transform="translate(62 56)">${mark}</g>
<text x="146" y="97" font-family="monospace" font-size="18" letter-spacing="2" fill="#574f43">OPEN SOURCE   /   AI INFRASTRUCTURE</text>
<g font-family="Helvetica, Arial, sans-serif" fill="#201f1b">
<text x="55" y="244" font-size="132" font-weight="700" letter-spacing="-6">RSI-Infra</text>
<text x="63" y="312" font-size="31" letter-spacing="-1">Multi-agent optimization for LLM inference</text>
</g>
<g transform="translate(746 -1) scale(.64)">${loop}</g>`,
);
writeFileSync(new URL("banner.svg", assets), banner);
