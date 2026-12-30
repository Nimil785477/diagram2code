// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* A colour wheel for steps and arrows. The way round is the hue, the way out is how strong it is,
   and the slider is how bright. The diagram shows a colour while it is chosen. */

const SOFT = ["#ffffff", "#e9eef2", "#dae8fc", "#d5f0ea", "#d5e8d4", "#fff2cc", "#ffe0c7", "#f8cecc", "#fbd5e5", "#e1d5e7"];
const STRONG = ["#16233b", "#64748b", "#2563eb", "#0e8a7d", "#3f8f3a", "#b8860b", "#d9660c", "#c93a3a", "#c2387a", "#7a4bb8"];

const wheel = {
  part: "fill", // fill, stroke, text, or the line of an arrow
  hue: 0, // degrees
  strength: 0, // 0 to 1
  bright: 1, // 0 to 1

  get hex() {
    const at = (n) => {
      const k = (n + wheel.hue / 60) % 6;
      return Math.round(255 * wheel.bright * (1 - wheel.strength * Math.max(0, Math.min(k, 4 - k, 1))));
    };
    return `#${[at(5), at(3), at(1)].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
  },
  set hex(value) {
    const [r, g, b] = rgb(value).map((v) => v / 255);
    const most = Math.max(r, g, b);
    const range = most - Math.min(r, g, b);
    // Grey has no hue. Keep the one from before, so that the mark does not jump.
    if (range) wheel.hue = (60 * (most === r ? (g - b) / range : most === g ? 2 + (b - r) / range : 4 + (r - g) / range) + 360) % 360;
    wheel.strength = most ? range / most : 0;
    wheel.bright = most;
  },

  /** The menu opens for one part of what is chosen. */
  begin(button) {
    wheel.part = button.id;
    wheel.hex = colorsOf(styledItem(), kindOf(page.styled))[wheel.part];
    $("color-name").textContent = button.dataset.name;
    const look = page.flow.look || {};
    const used = [...page.flow.nodes.flatMap((n) => [n.fill, n.stroke, n.text]), ...page.flow.edges.map((e) => e.stroke), ...Object.values(look)];
    const chart = [...new Set(used.map(toHex).filter(Boolean))].slice(0, 10);
    $("color-used-part").hidden = !chart.length;
    $("color-used").replaceChildren(...chart.map(wheel.swatch));
    $("color-more").replaceChildren(...(wheel.part === "fill" ? SOFT : STRONG).map(wheel.swatch));
    wheel.draw();
  },
  swatch(value) {
    const button = document.createElement("button");
    Object.assign(button, { type: "button", className: "swatch", title: value });
    button.setAttribute("aria-label", `Colour ${value}`);
    button.dataset.value = value;
    button.style.setProperty("--swatch", value);
    button.addEventListener("click", () => {
      wheel.hex = value;
      wheel.draw();
      wheel.put();
    });
    return button;
  },
  draw() {
    const { hex, hue, strength, bright } = wheel;
    const angle = (hue * Math.PI) / 180;
    $("wheel-mark").style.left = `${50 + 50 * strength * Math.cos(angle)}%`;
    $("wheel-mark").style.top = `${50 - 50 * strength * Math.sin(angle)}%`;
    $("wheel-mark").style.setProperty("--swatch", hex);
    $("wheel-disc").style.filter = `brightness(${bright})`;
    $("wheel").setAttribute("aria-valuenow", Math.round(hue));
    $("wheel").setAttribute("aria-valuetext", `${hex}, hue ${Math.round(hue)}, strength ${Math.round(100 * strength)}%`);
    $("bright").value = Math.round(100 * bright);
    const { bright: was } = wheel;
    wheel.bright = 1;
    $("bright").style.setProperty("--full", wheel.hex);
    wheel.bright = was;
    if (document.activeElement !== $("hex")) $("hex").value = hex;
    $("color-menu").querySelectorAll(".swatch").forEach((s) => s.setAttribute("aria-pressed", String(s.dataset.value === hex)));
  },
  /** Show the colour in the diagram before it is in the code. */
  preview() {
    wheel.draw();
    const { step, arrow } = page.styled || {};
    $(wheel.part).style.setProperty("--swatch", wheel.hex);
    if (step) $("canvas").querySelector(`.step[data-id="${CSS.escape(step)}"]`)?.style.setProperty(`--${wheel.part}`, wheel.hex);
    else if (arrow) $("canvas").querySelector(".way.is-here")?.style.setProperty("--line-color", wheel.hex);
  },
  put: () => restyle({ [wheel.part === "line" ? "stroke" : wheel.part]: wheel.hex }),

  /** The colour under the pointer on the wheel. */
  pick(event) {
    const { left, top, width } = $("wheel").getBoundingClientRect();
    const [x, y] = [(event.clientX - left) / (width / 2) - 1, 1 - (event.clientY - top) / (width / 2)];
    wheel.hue = ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
    wheel.strength = Math.min(1, Math.hypot(x, y));
    if (wheel.bright < 0.08) wheel.bright = 1; // on black, every colour would stay black
    wheel.preview();
  },
  paint() {
    const disc = $("wheel-disc");
    const pen = disc.getContext("2d");
    const size = disc.width;
    const dots = pen.createImageData(size, size);
    const kept = [wheel.hue, wheel.strength, wheel.bright];
    wheel.bright = 1;
    for (let i = 0; i < size * size; i++) {
      const [x, y] = [((i % size) + 0.5) / (size / 2) - 1, 1 - (Math.floor(i / size) + 0.5) / (size / 2)];
      wheel.hue = ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
      wheel.strength = Math.min(1, Math.hypot(x, y));
      const value = parseInt(wheel.hex.slice(1), 16);
      dots.data.set([value >> 16, (value >> 8) & 255, value & 255, 255], 4 * i);
    }
    pen.putImageData(dots, 0, 0);
    [wheel.hue, wheel.strength, wheel.bright] = kept;
  },
};

for (const id of ["fill", "stroke", "text", "line"]) $(id).addEventListener("click", () => wheel.begin($(id)));
$("wheel").addEventListener("pointerdown", (event) => {
  $("wheel").setPointerCapture(event.pointerId);
  wheel.pick(event);
});
$("wheel").addEventListener("pointermove", (event) => {
  if ($("wheel").hasPointerCapture(event.pointerId)) wheel.pick(event);
});
$("wheel").addEventListener("pointerup", wheel.put);
$("wheel").addEventListener("keydown", (event) => {
  const move = { ArrowLeft: [5, 0], ArrowRight: [-5, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[event.key];
  if (!move) return;
  event.preventDefault();
  wheel.hue = (wheel.hue + move[0] + 360) % 360;
  wheel.strength = Math.max(0, Math.min(1, wheel.strength + move[1]));
  wheel.preview();
});
$("wheel").addEventListener("keyup", (event) => {
  if (event.key.startsWith("Arrow")) wheel.put();
});
$("bright").addEventListener("input", () => {
  wheel.bright = $("bright").value / 100;
  wheel.preview();
});
$("bright").addEventListener("change", wheel.put);
$("hex").addEventListener("change", () => {
  const value = `#${$("hex").value.trim().replace(/^#/, "")}`;
  if (/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(value)) {
    wheel.hex = value;
    wheel.put();
  }
  $("hex").value = wheel.hex;
  wheel.draw();
});
$("hex").addEventListener("keydown", (event) => {
  if (event.key === "Enter") $("hex").blur();
});
// Take a colour from anywhere on the screen, such as from the original picture.
$("dropper").hidden = !("EyeDropper" in window);
$("dropper").addEventListener("click", async () => {
  try {
    wheel.hex = (await new EyeDropper().open()).sRGBHex;
    wheel.draw();
    wheel.put();
  } catch {
    // The person pressed Escape.
  }
});
wheel.paint();
