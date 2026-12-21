"use strict";
const $ = (id) => document.getElementById(id);
const github = "https://github.com/cuihangbin/RSI-Infra";
const captions = [
  [
    "The profiler isolates the work inside rms(). Timing samples are collected separately.",
    "分析器定位 rms() 的热点。计时在采集之外单独进行。",
  ],
  [
    "Two generators vary the number of independent accumulators in the same reduction.",
    "两种策略从相同的归约计算出发，改变独立累加器数量。",
  ],
  [
    "This excerpt from the recorded patch replaces Python arithmetic with a native call.",
    "这段实际补丁节选将 Python 运算替换为本地动态库调用。",
  ],
  [
    "Each child starts from the previous round’s selected source. The search uses no holdout samples.",
    "两个候选都从上一轮选出的源码出发。搜索过程中不会使用预留样本。",
  ],
  [
    "A fresh build sees a new width. A partial final block checks the kernel’s tail handling.",
    "重新编译后更换输入宽度，用不完整的末块检查边界处理。",
  ],
  [
    "The local stage retains a baseline pointer. The last line shows how to restore it.",
    "本机预发布目录保留了基线指针。最后一行演示如何切回原版。",
  ],
];
const roles = [
  [
    "Gateway",
    "网关",
    "cache_weight",
    "Send a shared prefix to a warm replica or to a shorter queue. A cache hit can cost more waiting time than it saves.",
    "在缓存命中和排队时间之间权衡。命中缓存所节省的计算时间，可能抵不过热门实例的排队时间。",
  ],
  [
    "Scheduler",
    "调度",
    "chunk_tokens",
    "Smaller prefill chunks let other requests run sooner, at the cost of more launches. The engine determines the exact budget semantics.",
    "预填充分块越小，其他请求就越早获得执行机会，但内核启动次数也会增加。实际预算语义由引擎决定。",
  ],
  [
    "Engine",
    "引擎",
    "memory_fraction",
    "Extra cache space may prevent evictions. Leave enough memory for the attention backend and temporary workspaces.",
    "更大的缓存空间可能减少淘汰，但也要给注意力后端和临时工作区保留显存。",
  ],
  [
    "Kernel",
    "算子",
    "attention",
    "Compare approved attention backends on the same request distribution. Check the effect on the entire service before recommending a switch.",
    "在同样的请求分布下比较候选注意力后端，评估对整个服务的影响后再建议切换。",
  ],
];
const tracks = [
  [
    "Serving",
    "推理服务",
    "serving",
    "Goodput ratio",
    "有效吞吐量比",
    "Compare the same engine version, replica layout and trace. Both tail latency limits and the quality gate apply.",
    "固定引擎版本、实例拓扑和请求轨迹。首 Token 延迟、每输出 Token 耗时和正确性均需达标。",
  ],
  [
    "Native CPU",
    "本机 CPU",
    "cpu",
    "RMSNorm speedup",
    "RMSNorm 加速比",
    "Compare the native kernel with the reference on held-out inputs. Group by CPU, compiler and software revision.",
    "在预留输入上比较本地内核与参考实现。按 CPU、编译器和软件版本分组。",
  ],
  [
    "Triton GPU",
    "Triton GPU",
    "triton",
    "RMSNorm speedup",
    "RMSNorm 加速比",
    "Use a CUDA device and record GPU type, PyTorch, Triton and driver versions. Keep profiling separate from timing.",
    "使用 CUDA 设备并记录 GPU、PyTorch、Triton 和驱动版本。计时与性能采集分开进行。",
  ],
];
let zh = new URLSearchParams(location.search).get("lang") === "zh";
let role = 0,
  track = 0,
  records = null,
  position = 0,
  playing = false,
  last = 0,
  index = -1;
const local = (en, cn) => (zh ? cn : en);
const fixed = [...document.querySelectorAll("[data-zh]")].map((el) => [
  el,
  el.textContent.trim().replace(/\s+/g, " "),
]);
function tabs(id, items, current, choose) {
  const container = $(id);
  container.replaceChildren();
  items.forEach((item, i) => {
    const button = document.createElement("button");
    const text = local(item[0], item[1]);
    button.setAttribute("aria-pressed", i === current);
    button.setAttribute("aria-label", text);
    if (id === "steps") {
      const num = document.createElement("small");
      num.textContent = "0" + (i + 1);
      button.append(num);
    }
    const label = document.createElement("span");
    label.textContent = text;
    button.append(label);
    button.onclick = () => {
      choose(i);
      container.children[i].focus({ preventScroll: true });
    };
    container.append(button);
  });
}
function specialist(i) {
  role = i;
  tabs("agents", roles, i, specialist);
  $("knob").textContent = roles[i][2];
  $("tradeoff").textContent = local(...roles[i].slice(3));
}
function board(i) {
  track = i;
  tabs("tracks", tracks, i, board);
  const r = tracks[i];
  $("metric").textContent = local(r[3], r[4]);
  $("protocol").textContent = local(r[5], r[6]);
  $("unit").textContent = local(r[3], r[4]) + " ↑";
  $("rows").replaceChildren();
  if (!records) {
    $("empty").textContent =
      records === null
        ? local("Loading…", "加载中…")
        : local("Could not load the board. Retry online.", "无法加载，请联网重试。");
    return;
  }
  const entries = records
    .filter((e) => e.track === r[2])
    .sort((a, b) => a.environment.localeCompare(b.environment) || b.speedup - a.speedup);
  $("empty").textContent = entries.length
    ? ""
    : local("No published runs yet. Submissions are open.", "暂无公开成绩，欢迎提交可复现实验。");
  const groups = new Map();
  for (const entry of entries) {
    const env = entry.environment;
    const group = groups.get(env) || { count: 0 };
    group.count++;
    if (group.last !== entry.speedup) group.rank = group.count;
    group.last = entry.speedup;
    groups.set(env, group);
    const row = $("rows").insertRow();
    [group.rank, entry.name, env, entry.speedup.toFixed(3) + "×"].forEach(
      (value) => (row.insertCell().textContent = value),
    );
    const a = document.createElement("a");
    a.textContent = local("Inspect ↗", "查看 ↗");
    a.className = "out";
    if (/^https:\/\/github\.com\//.test(entry.evidence)) a.href = entry.evidence;
    row.insertCell().append(a);
  }
}
const duration = 31500;
function setPlay(value) {
  playing = value;
  last = performance.now();
  $("play").textContent = playing ? local("Ⅱ Pause", "Ⅱ 暂停") : local("▶ Play", "▶ 播放");
}
function render(force = false) {
  const next = Math.floor(position / 5250);
  if (force || index !== next) {
    index = next;
    tabs("steps", replay, next, (i) => {
      setPlay(false);
      position = i * 5250 + 3500;
      render(true);
    });
    $("filename").textContent = "0" + (next + 1) + " / 06   " + local(...replay[next]);
    $("caption").textContent = local(...captions[next]);
  }
  const count = playing
    ? Math.min(replay[index][2].length, 1 + Math.floor((position % 5250) / 430))
    : replay[index][2].length;
  if (force || $("code").dataset.state !== index + "-" + count) {
    $("code").dataset.state = index + "-" + count;
    $("code").replaceChildren();
    replay[index][2].slice(0, count).forEach((line, i) => {
      const span = document.createElement("span");
      span.textContent = (i ? "\n" : "") + line;
      span.className = { "+": "add", "-": "del", $: "prompt", "#": "prompt" }[line[0]] || "";
      $("code").append(span);
    });
  }
  $("scrub").value = position;
  $("time").textContent = "00:" + String(Math.floor(position / 1000)).padStart(2, "0");
  $("status").textContent = local("Trace replay", "轨迹回放");
}
function tick() {
  if (playing) {
    const now = performance.now();
    position += now - last;
    last = now;
    if (position >= duration) {
      position = duration - 1;
      setPlay(false);
    }
    render();
  }
}
setInterval(tick, 80);
$("watch").onclick = () => {
  position = 0;
  setPlay(true);
  render();
};
$("play").onclick = () => {
  if (position >= duration - 1) position = 0;
  setPlay(!playing);
  render();
};
$("again").onclick = () => {
  position = 0;
  setPlay(true);
  render();
};
$("scrub").oninput = (e) => {
  setPlay(false);
  position = +e.target.value;
  render();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) setPlay(false);
});
function translate() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  $("lang").textContent = local("中文", "EN");
  document.title = local(
    "RSI-Infra — Multi-agent inference optimization",
    "RSI-Infra — 多智能体推理优化框架",
  );
  fixed.forEach(([el, en]) => (el.textContent = local(en, el.dataset.zh)));
  for (const el of document.querySelectorAll("[data-doc]"))
    el.href = github + "/blob/main/docs/" + el.dataset.doc + (zh ? ".zh-CN" : "") + ".md";
  for (const el of document.querySelectorAll("[data-case]"))
    el.href = local("dmtp.html", "dmtp.html?lang=zh");
  for (const el of document.querySelectorAll("[data-notes]"))
    el.href = local("notes.html", "notes.html?lang=zh");
  $("rules").href = github + "/blob/main/benchmarks/README" + (zh ? ".zh-CN" : "") + ".md";
  specialist(role);
  board(track);
  setPlay(playing);
  render(true);
}
$("lang").onclick = () => {
  zh = !zh;
  history.replaceState(null, "", location.pathname + (zh ? "?lang=zh" : "") + location.hash);
  translate();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("commands").textContent);
    $("copy").textContent = local("Copied ✓", "已复制 ✓");
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("commands"));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    $("copy").textContent = local("Select & copy", "请手动复制");
  }
  setTimeout(() => ($("copy").textContent = local("Copy commands", "复制命令")), 2200);
};
translate();
fetch("leaderboard.json")
  .then((r) => r.json())
  .then((data) => {
    records = data;
    board(track);
  })
  .catch(() => {
    records = false;
    board(track);
  });
function menu(open) {
  $("nav").classList.toggle("open", open);
  $("menu").setAttribute("aria-expanded", String(open));
}
$("menu").onclick = () => menu(!$("nav").classList.contains("open"));
$("nav").onclick = () => menu(false);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") menu(false);
});
