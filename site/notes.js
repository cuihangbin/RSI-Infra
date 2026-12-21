const byId = (id) => document.getElementById(id);
const url = new URL(location.href);
const zh = url.searchParams.get("lang") === "zh";
const local = (en, cn) => (zh ? cn : en);
const step = byId("step");
if (zh) {
  document.documentElement.lang = "zh-CN";
  document.title = "推理实验手记 02 · Hangbin / RSI-Infra";
  document.querySelectorAll("[data-zh]").forEach((el) => (el.textContent = el.dataset.zh));
  byId("lang").textContent = "EN";
  byId("previous").href = "dmtp.html?lang=zh";
  byId("home").href = "./?lang=zh";
  byId("source").href = byId("source").href.replace(".md", ".zh-CN.md");
}
byId("lang").onclick = () => {
  if (zh) url.searchParams.delete("lang");
  else url.searchParams.set("lang", "zh");
  location.assign(url);
};
const labels = {
  "gateway/cache_weight=1.0": local("Gateway 1.0", "网关权重 1.0"),
  "gateway/cache_weight=0.5": local("Gateway 0.5", "网关权重 0.5"),
  "engine/memory_fraction=0.9": local("Memory 90%", "显存比例 90%"),
  "scheduler/chunk_tokens=2048": local("Chunk 2048", "分块 2048"),
  "kernel/attention=triton": local("Kernel (Triton)", "内核（Triton）"),
};
function render(data) {
  const runs = [data.first, data.repeat];
  step.max = data.first.length;
  const selected = Number(url.searchParams.get("trial"));
  if (Number.isInteger(selected) && selected >= 1 && selected <= data.first.length)
    step.value = selected;
  function draw() {
    const idx = Number(step.value) - 1;
    byId("position").textContent = step.value + " / " + step.max;
    document.querySelectorAll("#runs>div").forEach((panel, i) => {
      const name = runs[i][idx],
        m = data.trials[name];
      panel.querySelector(".trackline").replaceChildren(
        ...runs[i].map((item, j) => {
          const mark = document.createElement("span");
          mark.classList.toggle("winner", item === data.winner);
          mark.classList.toggle("current", idx === j);
          return mark;
        }),
      );
      panel.querySelector("strong").textContent = name
        .split(" + ")
        .map((key) => labels[key] || key)
        .join(" + ");
      panel.querySelector(":scope > span").textContent =
        m.goodput.toFixed(2) + local(" good requests/s", " 有效请求/秒");
      panel.querySelector("small").textContent =
        "P99 TTFT " +
        m.ttft_ms.toFixed(1) +
        " ms · " +
        (m.verdict === "pass" ? local("Pass", "通过") : local("Rejected", "未通过"));
    });
  }
  step.oninput = () => {
    draw();
    url.searchParams.set("trial", step.value);
    history.replaceState(null, "", url);
  };
  draw();
  byId("lab").hidden = false;
  byId("fallback").hidden = true;
}
fetch("coordination.json")
  .then((r) => r.json())
  .then(render)
  .catch(() => {
    byId("fallback").hidden = false;
  });
