"use strict";
const el = (id) => document.getElementById(id);
const pct = (x) => (x == null ? "—" : (100 * x).toFixed(1) + "%");
const colors = { precision: "#007a68", recall: "#484cc6" };
const slider = el("slider");

function plot(points, current) {
  const x = (t) => 43 + 4.81 * t;
  const y = (fraction) => 10 + 171 * (1 - fraction);
  const parts = [];
  for (const t of [0, 25, 50, 75, 100]) {
    const yy = y(t / 100);
    parts.push(`<path d="M43 ${yy}H524" stroke="#dee6e3" stroke-dasharray="4 4"/>
        <text x="34" y="${yy + 4}" text-anchor="end">${t}%</text>
        <text x="${x(t)}" y="205" text-anchor="middle">${t}%</text>`);
  }
  const xx = x(current.threshold);
  parts.push(
    `<path d="M${xx} 8V181" stroke="#385958" stroke-dasharray="3 3"/>`,
  );
  for (const [key, color] of Object.entries(colors)) {
    const line = points
      .filter((p) => p[key] != null)
      .map((p) => x(p.threshold) + "," + y(p[key]))
      .join(" ");
    parts.push(
      `<polyline fill="none" points="${line}" stroke="${color}" stroke-width="2.7" stroke-linejoin="round"/>`,
    );
    if (current[key] != null)
      parts.push(
        `<circle cx="${xx}" cy="${y(current[key])}" r="5" fill="${color}" stroke="white" stroke-width="2"/>`,
      );
  }
  el("chart").innerHTML = parts.join("");
}

function draw(report, model) {
  const p = model.points[Number(slider.value)];
  el("cutoff").textContent = p.threshold + "%";
  slider.setAttribute("aria-valuetext", p.threshold + " percent");
  el("mode").textContent =
    p.threshold === model.cutoff ? "CV threshold" : "Exploratory";
  for (const key of ["precision", "recall", "accuracy"])
    el(key).textContent = pct(p[key]);
  el("f1").textContent = p.f1.toFixed(3);
  el("summary").textContent =
    `The model detects ${p.tp} of ${report.positives} departures and raises ${p.fp} false alarm${p.fp === 1 ? "" : "s"} across ${report.test} cases.`;
  const cells = [];
  for (const kind of ["tp", "fn", "fp", "tn"]) {
    el(kind).textContent = p[kind];
    cells.push(`<i class="${kind}"></i>`.repeat(p[kind]));
  }
  el("grid").innerHTML = cells.join("");
  plot(model.points, p);
}

function setup(report) {
  let model = report.models[report.winner];
  const buttons = document.querySelectorAll("[data-model]");
  function select(key) {
    model = report.models[key];
    for (const b of buttons)
      b.setAttribute("aria-pressed", b.dataset.model === key);
    slider.value = model.cutoff;
    draw(report, model);
  }
  for (const b of buttons) b.onclick = () => select(b.dataset.model);
  slider.oninput = () => draw(report, model);
  el("reset").onclick = () => {
    slider.value = model.cutoff;
    draw(report, model);
  };
  el("baseline").textContent =
    pct(report.baseline.point.accuracy) + " accurate";
  const models = Object.values(report.models);
  const rows = models.map((m) => [
    m.name,
    m.cutoff + "%",
    m.ap,
    m.points[m.cutoff],
  ]);
  rows.push(["Always stays", "—", report.baseline.ap, report.baseline.point]);
  for (const [name, cut, ap, p] of rows) {
    const tr = el("rows").insertRow();
    for (const cell of [
      name,
      cut,
      ap.toFixed(3),
      pct(p.precision),
      pct(p.recall),
      p.f1.toFixed(3),
      pct(p.accuracy),
    ])
      tr.insertCell().textContent = cell;
  }
  el("interval").textContent =
    "95% bootstrap intervals for test average precision from 1,000 stratified resamples of fixed predictions — " +
    models
      .map((m) => m.name + " " + m.interval.map((v) => v.toFixed(3)).join("–"))
      .join(", ") +
    ". These exclude training uncertainty.";
  el("download").onclick = () => {
    const keys = [
      "threshold",
      "tp",
      "fp",
      "fn",
      "tn",
      "precision",
      "recall",
      "f1",
      "accuracy",
    ];
    const csv = [
      ["model", "cv_threshold", "average_precision", ...keys].join(","),
    ];
    for (const m of models)
      for (const p of m.points)
        csv.push([m.name, m.cutoff, m.ap, ...keys.map((k) => p[k])].join(","));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([csv.join("\r\n")], { type: "text/csv" }),
    );
    link.download = "attrition-thresholds.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  select(report.winner);
}

fetch("report.json")
  .then((response) => response.json())
  .then(setup)
  .catch(() => {
    el("error").textContent =
      "Cannot load the report. Serve the docs folder via HTTP or use the standalone HTML file.";
  });
