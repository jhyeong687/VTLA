const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const contentsLinks = [...document.querySelectorAll(".contents a")];
const chapters = contentsLinks.map((link) => document.querySelector(link.hash));
const progress = document.querySelector(".reading-progress span");
const masthead = document.querySelector(".masthead");
let scrollFrame = 0;

function updateReadingPosition() {
  scrollFrame = 0;
  const root = document.documentElement;
  const distance = root.scrollHeight - root.clientHeight;
  progress.style.transform = `scaleX(${distance > 0 ? scrollY / distance : 0})`;

  const marker = masthead.offsetHeight + Math.min(innerHeight * 0.28, 180);
  let active = 0;
  chapters.forEach((chapter, index) => {
    if (chapter.getBoundingClientRect().top <= marker) active = index;
  });
  if (distance > 0 && scrollY >= distance - 2) active = chapters.length - 1;
  contentsLinks.forEach((link, index) => {
    if (index === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}

function requestReadingPosition() {
  if (!scrollFrame) scrollFrame = requestAnimationFrame(updateReadingPosition);
}

addEventListener("scroll", requestReadingPosition, { passive: true });
addEventListener("resize", requestReadingPosition);
addEventListener("load", requestReadingPosition);
document.querySelectorAll("details").forEach((details) => {
  details.addEventListener("toggle", requestReadingPosition);
});
requestReadingPosition();

if ("IntersectionObserver" in window) {
  const revealObserver = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      revealObserver.unobserve(target);
      if (reducedMotion.matches) continue;
      target.animate(
        [{ opacity: .55, transform: "translateY(12px)" }, { opacity: 1, transform: "translateY(0)" }],
        { duration: 440, easing: "cubic-bezier(.22,.78,.33,1)" }
      );
    }
  }, { threshold: .12 });
  document.querySelectorAll(".chapter > h2, .chapter > .instrument, .key-facts, .finding").forEach((element) => {
    revealObserver.observe(element);
  });
}

const architecture = document.querySelector("#architecture");
const variants = {
  baseline: {
    encoder: "Bypassed",
    detail: "Tactile input disabled",
    observe: "The policy receives RGB frames, the task instruction and the robot’s joint state.",
    condition: "A0 passes the image and prompt tokens to the action expert without any tactile input.",
    conditionPaths: [["expert"]]
  },
  prefix: {
    encoder: "CNN encoder",
    detail: "Contact map to prefix token",
    observe: "The policy reads three camera views, the instruction, joint positions and both fingertip force maps.",
    condition: "A1.5 inserts one CNN tactile token between the image and prompt tokens in the PaliGemma prefix.",
    conditionPaths: [["token"], ["expert"]]
  },
  gated: {
    encoder: "Contact statistics",
    detail: "Local and global force features",
    observe: "The policy reads three camera views, the instruction, joint positions and both fingertip force maps.",
    condition: "A2 sends gated tactile features directly to the action expert alongside the shared context.",
    conditionPaths: [["expert", "gate"]]
  }
};

function setupArchitecture(figure) {
  const flow = figure.querySelector(".flow");
  const svg = flow.querySelector(".flow-connections");
  const variantsInput = figure.querySelector(".variant-select");
  const controls = figure.querySelector(".flow-controls");
  const stepButtons = [...controls.querySelectorAll("[data-step]")];
  const play = controls.querySelector(".flow-play");
  const playLabel = play.querySelector("[data-flow-play-label]");
  const stepNote = figure.querySelector("[data-flow-step]");
  const stages = ["observe", "condition", "predict"];
  const svgNS = "http://www.w3.org/2000/svg";
  let playbackTimer;
  let frameId;

  // Each edge names its actual endpoints. Mobile changes the ports, not the data flow.
  const routes = {
    vision: { from: ".context", to: ".prefix", desktop: ["right", "left", .36, .36], mobile: ["bottom", "top"] },
    contact: { from: ".touch", to: ".encoder", desktop: ["right", "left"], mobile: ["bottom", "top"], tactile: true },
    token: { from: ".encoder", to: ".prefix", desktop: ["right", "left", .38, .77], mobile: ["left", "right"], tactile: true },
    gate: { from: ".encoder", to: ".expert", desktop: ["right", "left", .55, .55], mobile: ["bottom", "top"], tactile: true },
    expert: { from: ".prefix", to: ".expert", desktop: ["bottom", "top"], mobile: ["bottom", "top"] },
    chunk: { from: ".expert", to: ".action", desktop: ["right", "left"], mobile: ["bottom", "top"] }
  };

  for (const [key, route] of Object.entries(routes)) {
    const group = document.createElementNS(svgNS, "g");
    group.dataset.route = key;
    const line = document.createElementNS(svgNS, "path");
    const signal = document.createElementNS(svgNS, "circle");
    line.setAttribute("class", "connection");
    signal.setAttribute("class", "flow-signal");
    signal.setAttribute("r", "4.8");
    if (route.tactile) {
      group.setAttribute("data-contact", "");
      line.classList.add("tactile");
      signal.classList.add("tactile");
    }
    group.append(line, signal);
    svg.append(group);
    route.line = line;
    route.signal = signal;
  }

  function drawRoutes() {
    const bounds = flow.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const mobile = getComputedStyle(flow).getPropertyValue("--vertical-paths").trim() === "1";
    svg.setAttribute("viewBox", `0 0 ${bounds.width} ${bounds.height}`);

    function port(selector, side, fraction) {
      const rect = flow.querySelector(selector).getBoundingClientRect();
      const left = rect.left - bounds.left;
      const top = rect.top - bounds.top;
      switch (side) {
        case "top": return [left + rect.width * fraction, top];
        case "bottom": return [left + rect.width * fraction, top + rect.height];
        case "left": return [left, top + rect.height * fraction];
        default: return [left + rect.width, top + rect.height * fraction];
      }
    }

    function connectionPath(route) {
      const [startSide, endSide, startPort = .5, endPort = .5] = mobile ? route.mobile : route.desktop;
      const [x1, y1] = port(route.from, startSide, startPort);
      const [targetX, targetY] = port(route.to, endSide, endPort);
      const endGap = 4;
      const start = `M ${x1} ${y1}`;
      // Vertical paths stay centered under their source, including both Gemma inputs.
      if (endSide === "top") return `${start} V ${targetY - endGap}`;

      const x2 = targetX + (endSide === "left" ? -endGap : endGap);
      if (Math.abs(targetY - y1) < .5) return `${start} H ${x2}`;

      // The desktop prefix path bends between columns and enters the card horizontally.
      const midX = (x1 + x2) / 2;
      const bend = Math.min(8, Math.abs(x2 - x1) / 3, Math.abs(targetY - y1) / 2);
      const dx = Math.sign(x2 - x1) * bend;
      const dy = Math.sign(targetY - y1) * bend;
      return [
        start,
        `H ${midX - dx}`,
        `Q ${midX} ${y1} ${midX} ${y1 + dy}`,
        `V ${targetY - dy}`,
        `Q ${midX} ${targetY} ${midX + dx} ${targetY}`,
        `H ${x2}`
      ].join(" ");
    }

    for (const route of Object.values(routes)) {
      const path = connectionPath(route);
      if (route.line.getAttribute("d") === path) continue;
      // Recreate changed paths so equal-length edges cannot retain old SVG coordinates.
      const line = route.line.cloneNode(false);
      line.setAttribute("d", path);
      route.line.replaceWith(line);
      route.line = line;
      route.length = line.getTotalLength();
    }
  }

  function stopSignals() {
    cancelAnimationFrame(frameId);
    for (const route of Object.values(routes)) route.signal.style.opacity = 0;
  }

  // Edges in one group advance together. Only the prefix variant chains two groups.
  function sendSignals(groups) {
    const start = performance.now();
    function tick(now) {
      const elapsed = Math.max(0, now - start);
      groups.forEach((keys, index) => {
        const t = (elapsed - 850 * index) / 780;
        for (const key of keys) {
          const { line, length, signal } = routes[key];
          if (t < 0 || t >= 1) {
            signal.style.opacity = 0;
            continue;
          }
          const point = line.getPointAtLength(t * length);
          signal.setAttribute("cx", point.x);
          signal.setAttribute("cy", point.y);
          signal.style.opacity = Math.min(1, t * 8, (1 - t) * 8);
        }
      });
      if (elapsed < groups.length * 850) frameId = requestAnimationFrame(tick);
    }
    frameId = requestAnimationFrame(tick);
  }

  function selectStage(stage, animate) {
    const variant = variants[figure.dataset.variant];
    flow.dataset.stage = stage;
    stepButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.step === stage));
    });
    const prediction = "The action expert predicts 50 steps of target positions for five arm joints and the gripper.";
    stepNote.textContent = stage === "predict" ? prediction : variant[stage];

    stopSignals();
    if (!animate || reducedMotion.matches) return;

    const inputs = figure.dataset.variant === "baseline" ? ["vision"] : ["vision", "contact"];
    sendSignals({ observe: [inputs], condition: variant.conditionPaths, predict: [["chunk"]] }[stage]);
  }

  function stopPlayback() {
    clearTimeout(playbackTimer);
    playbackTimer = undefined;
    play.removeAttribute("data-playing");
    playLabel.textContent = "Play signal flow";
  }

  function playSequence() {
    play.setAttribute("data-playing", "");
    playLabel.textContent = "Stop playback";
    let index = 0;
    function next() {
      const stage = stages[index];
      if (!stage) {
        stopPlayback();
        return;
      }
      selectStage(stage, true);
      index += 1;
      playbackTimer = setTimeout(next, stage === "condition" ? 2200 : 1600);
    }
    next();
  }

  function showVariant(key, animate) {
    const variant = variants[key];
    figure.dataset.variant = key;
    figure.querySelector("[data-encoder-title]").textContent = variant.encoder;
    figure.querySelector("[data-encoder-detail]").textContent = variant.detail;
    drawRoutes();
    selectStage("condition", animate);
  }

  variantsInput.addEventListener("change", (event) => {
    stopPlayback();
    showVariant(event.target.value, true);
  });
  stepButtons.forEach((button) => {
    button.addEventListener("click", () => {
      stopPlayback();
      selectStage(button.dataset.step, true);
    });
  });
  play.addEventListener("click", () => {
    if (play.hasAttribute("data-playing")) {
      stopPlayback();
      stopSignals();
    } else {
      playSequence();
    }
  });
  reducedMotion.addEventListener("change", () => {
    if (reducedMotion.matches) stopSignals();
  });

  const legend = figure.querySelector(".flow-legend");
  [variantsInput, flow, controls, stepNote, legend].forEach((element) => { element.hidden = false; });
  figure.querySelector("[data-flow-fallback]").hidden = true;
  showVariant(variantsInput.querySelector(":checked").value, false);
  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(drawRoutes);
    observer.observe(flow);
    flow.querySelectorAll(".flow-node").forEach((node) => observer.observe(node));
  }
  else addEventListener("resize", drawRoutes);
}
setupArchitecture(architecture);

const metrics = {
  first: { label: "First-action MAE · lower is better", max: 10, ticks: ["0", "5", "10"], lowerIsBetter: true },
  chunk: { label: "Chunk MAE · lower is better", max: 10, ticks: ["0", "5", "10"], lowerIsBetter: true },
  direction: { label: "Direction agreement · higher is better", max: 100, ticks: ["0", "50%", "100%"], lowerIsBetter: false },
  time: { label: "Mean inference time · lower is better", max: .25, ticks: ["0", "0.125 s", "0.25 s"], lowerIsBetter: true }
};
const chart = document.querySelector(".chart");
const results = document.querySelector("#results");
const metricSelect = document.querySelector(".metric-select");
function showMetric(key) {
  const metric = metrics[key];
  const cells = [...results.querySelectorAll(`[data-metric="${key}"]`)];
  const numbers = cells.map((cell) => parseFloat(cell.textContent));
  const best = metric.lowerIsBetter ? Math.min(...numbers) : Math.max(...numbers);
  chart.querySelector(".chart-label").textContent = metric.label;
  cells.forEach((cell, index) => {
    const row = chart.querySelector(`[data-model="${cell.parentElement.dataset.model}"]`);
    row.classList.toggle("featured", numbers[index] === best);
    row.querySelector("output").textContent = cell.textContent;
    row.querySelector(".bar").style.setProperty("--bar-width", `${numbers[index] / metric.max * 100}%`);
  });
  chart.querySelectorAll(".chart-axis span").forEach((tick, index) => {
    tick.textContent = metric.ticks[index];
  });
}
metricSelect.addEventListener("change", (event) => showMetric(event.target.value));
showMetric(metricSelect.querySelector(":checked").value);
metricSelect.hidden = false;

function setupDemo(player) {
  const video = player.querySelector("video");
  if (!video.canPlayType("video/mp4")) return;

  const transport = player.querySelector(".transport");
  const button = transport.querySelector("button");
  const label = button.querySelector(".transport-label");
  const seek = transport.querySelector(".seek");
  const clock = transport.querySelector(".time");
  const cue = player.querySelector(".contact-cue");
  const slow = player.querySelector(".half-speed");
  const note = player.querySelector(".cue-note");

  function timestamp(seconds) {
    const whole = Math.floor(seconds);
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  }

  function updateTime() {
    const duration = Number(seek.max);
    seek.value = Math.min(video.currentTime, duration);
    clock.value = `${timestamp(Number(seek.value))} / ${timestamp(duration)}`;
  }

  function updateDuration() {
    if (!Number.isFinite(video.duration)) return;
    seek.max = video.duration;
    seek.disabled = false;
    if (!video.controls) {
      note.hidden = true;
      cue.hidden = slow.hidden = false;
    }
    updateTime();
  }

  function updateButton() {
    const playing = !video.paused && !video.ended;
    button.toggleAttribute("data-playing", playing);
    label.textContent = playing ? "Pause" : "Play";
  }

  function restoreNativeControls() {
    transport.hidden = true;
    cue.hidden = slow.hidden = true;
    note.hidden = false;
    video.controls = true;
  }

  async function startVideo() {
    if (video.ended) video.currentTime = 0;
    button.disabled = true;
    try {
      await video.play();
    } catch {
      restoreNativeControls();
    } finally {
      button.disabled = false;
    }
  }

  button.addEventListener("click", () => {
    if (!video.paused && !video.ended) video.pause();
    else startVideo();
  });
  cue.addEventListener("click", () => {
    video.currentTime = Math.max(0, Number(cue.dataset.time) - .65);
    startVideo();
  });
  slow.addEventListener("click", () => {
    video.playbackRate = video.playbackRate === 1 ? .5 : 1;
    slow.setAttribute("aria-pressed", String(video.playbackRate === .5));
  });
  video.addEventListener("play", () => {
    document.querySelectorAll("#demo video").forEach((other) => {
      if (other !== video) other.pause();
    });
  });
  seek.addEventListener("input", () => {
    video.currentTime = Number(seek.value);
    updateTime();
  });
  video.addEventListener("loadedmetadata", updateDuration);
  video.addEventListener("timeupdate", updateTime);
  video.addEventListener("play", updateButton);
  video.addEventListener("pause", updateButton);
  video.addEventListener("ended", updateButton);
  video.addEventListener("error", restoreNativeControls);
  video.querySelector("source").addEventListener("error", restoreNativeControls);
  if (video.error) return;
  video.controls = false;
  transport.hidden = false;
  updateDuration();
}
document.querySelectorAll("#demo .demo").forEach(setupDemo);

// Inspect individual cycles without reordering the recorded trace.
function setupTimingTrace() {
  const graph = document.querySelector(".loop-bars");
  const bars = [...graph.children];
  const input = document.querySelector("#cycle");
  const time = document.querySelector("#elapsed");
  const count = document.querySelector("#cycle-n");
  let current;
  function inspect() {
    current?.classList.remove("selected");
    current = bars[input.valueAsNumber - 1];
    current.classList.add("selected");
    count.value = input.value + " / " + bars.length;
    time.value = (Number(current.dataset.ms) / 1000).toFixed(2) + " s";
    input.setAttribute("aria-valuetext", "Observation " + input.value + " of " + bars.length + ", " + time.value);
  }
  function pick(event) {
    const bounds = graph.getBoundingClientRect();
    input.value = 1 + Math.floor((event.clientX - bounds.left) * bars.length / bounds.width);
    inspect();
  }
  graph.addEventListener("pointerdown", pick);
  graph.addEventListener("pointermove", (event) => {
    if (event.buttons || event.pointerType === "mouse") pick(event);
  });
  input.addEventListener("input", inspect);
  input.parentElement.hidden = false;
  inspect();
}
setupTimingTrace();
