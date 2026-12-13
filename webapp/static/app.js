"use strict";

const $ = (sel) => document.querySelector(sel);

const fmtOrigin = new Intl.DateTimeFormat("en-GB", {
  weekday: "short", day: "2-digit", month: "short", year: "numeric",
  hour: "2-digit", minute: "2-digit", hour12: false,
});
const fmtRow = new Intl.DateTimeFormat("en-GB", {
  weekday: "short", day: "2-digit", month: "short",
  hour: "2-digit", minute: "2-digit", hour12: false,
});
const fmtPeak = new Intl.DateTimeFormat("en-GB", {
  weekday: "short", day: "2-digit", month: "short",
  hour: "2-digit", minute: "2-digit", hour12: false,
});
const fmtDay = new Intl.DateTimeFormat("en-GB", {
  day: "2-digit", month: "short", year: "numeric",
});

const num = (v) => Number(v).toLocaleString("en-GB", { maximumFractionDigits: 1 });

init();

async function init() {
  let payload;
  try {
    const response = await fetch("/api/forecast");
    payload = await response.json();
  } catch (err) {
    showError("Could not reach the server. Is webapp/app.py running?");
    return;
  }

  if (!payload.ok) {
    showError(payload.error || "Forecast is not available.");
    return;
  }
  render(payload);
}

function render(data) {
  const unit = data.unit;

  $("#origin").textContent = fmtOrigin.format(new Date(data.origin));
  $("#source-note").textContent =
    `${num(data.data.rows)} hourly rows · ${fmtDay.format(new Date(data.data.start))} – ${fmtDay.format(new Date(data.data.end))}`;
  $("#model-badge").textContent =
    `${data.model.layers}×${data.model.hidden} LSTM · ${num(data.model.params)} params`;
  $("#unit-pill").textContent = unit;

  // ------------------------------------------------------------- stat cards
  $("#peak").textContent = `${data.summary.peak.toFixed(2)} ${unit}`;
  $("#peak-at").textContent = `at ${fmtPeak.format(new Date(data.summary.peak_at))}`;
  $("#average").textContent = `${data.summary.average.toFixed(2)} ${unit}`;
  $("#energy").textContent = `${num(data.summary.energy)} MWh`;

  const metrics = data.metrics && data.metrics.test;
  const mape = metrics && metrics.LSTM ? metrics.LSTM.MAPE_pct : null;
  $("#mape").textContent = mape == null ? "—" : `${mape.toFixed(2)} %`;

  // ------------------------------------------------------------ forecast table
  const max = Math.max(...data.forecast.map((p) => p.v));
  $("#forecast-rows").innerHTML = data.forecast
    .map((p) => {
      const isPeak = p.v === max;
      const width = Math.max(4, (p.v / max) * 100).toFixed(0);
      return `<tr class="${isPeak ? "peak" : ""}">
        <td>${fmtRow.format(new Date(p.t))}${isPeak ? '<span class="peak-tag">peak</span>' : ""}</td>
        <td class="num">${p.v.toFixed(2)}</td>
        <td class="bar-col"><span class="bar" style="--w:${width}%"></span></td>
      </tr>`;
    })
    .join("");

  // ------------------------------------------------------------ metrics table
  if (metrics) {
    const labels = {
      LSTM: "LSTM",
      naive_24h: "Seasonal naive 24 h",
      naive_168h: "Seasonal naive 168 h",
      mean_24h: "Last-day mean",
    };
    $("#metrics-rows").innerHTML = ["LSTM", "naive_24h", "naive_168h", "mean_24h"]
      .filter((key) => metrics[key])
      .map((key) => {
        const m = metrics[key];
        return `<tr class="${key === "LSTM" ? "best" : ""}">
        <td>${labels[key]}</td>
        <td class="num">${m.MAE.toFixed(3)}</td>
        <td class="num">${m.RMSE.toFixed(3)}</td>
        <td class="num">${m.R2.toFixed(3)}</td>
      </tr>`;
      })
      .join("");

    if (data.metrics.improvement_pct != null) {
      $("#improvement").innerHTML =
        `<strong>${data.metrics.improvement_pct.toFixed(1)} % lower MAE</strong> than the best seasonal-naive baseline on the held-out test set.`;
    }
  } else {
    $("#improvement").textContent = "Run main.py to generate test metrics.";
  }

  $("#meta").innerHTML =
    `Window ${data.model.window} h → horizon ${data.model.horizon} h · ${data.model.layers} LSTM layers<br>` +
    `Metrics computed on the last 15 % of the series · point forecast, no uncertainty bands`;

  drawChart(data, unit);
}

function drawChart(data, unit) {
  if (typeof Chart === "undefined") {
    $(".chart-wrap").innerHTML =
      '<p class="error" style="margin:0">Chart.js could not load (offline?). The forecast table below still works.</p>';
    return;
  }
  const history = data.history;
  const forecast = data.forecast;
  const points = [...history, ...forecast];
  const lastObserved = history[history.length - 1].v;

  const short = new Intl.DateTimeFormat("en-GB", {
    weekday: "short", hour: "2-digit", hour12: false,
  });

  const labels = points.map((p) => {
    const d = new Date(p.t);
    const parts = short.formatToParts(d);
    const weekday = parts.find((x) => x.type === "weekday").value;
    const hour = parts.find((x) => x.type === "hour").value;
    return [weekday, `${hour}:00`];
  });

  const observed = [...history.map((p) => p.v), ...Array(forecast.length).fill(null)];
  const predicted = [
    ...Array(history.length - 1).fill(null),
    lastObserved,
    ...forecast.map((p) => p.v),
  ];

  const nowLine = {
    id: "nowLine",
    afterDatasetsDraw(chart, _args, opts) {
      if (!opts || opts.index == null) return;
      const x = chart.scales.x.getPixelForValue(opts.index + 0.5);
      const { top, bottom, right } = chart.chartArea;
      const ctx = chart.ctx;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#9ca3af";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#6b7280";
      ctx.font = "10px system-ui, sans-serif";
      const flip = x > right - 48;
      ctx.textAlign = flip ? "right" : "left";
      ctx.fillText("now", x + (flip ? -6 : 6), top + 12);
      ctx.restore();
    },
  };
  Chart.register(nowLine);

  new Chart($("#chart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Observed",
          data: observed,
          borderColor: "#111827",
          backgroundColor: "#111827",
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          tension: 0.25,
        },
        {
          label: "Forecast",
          data: predicted,
          borderColor: "#f59e0b",
          backgroundColor: "#f59e0b",
          borderWidth: 2.6,
          pointRadius: 0,
          pointHoverRadius: 4,
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      layout: { padding: { top: 4, right: 4 } },
      plugins: {
        legend: { display: false },
        nowLine: { index: history.length - 1 },
        tooltip: {
          backgroundColor: "#111827",
          padding: 10,
          cornerRadius: 8,
          titleFont: { size: 11.5 },
          bodyFont: { size: 12 },
          callbacks: {
            title: (items) => fmtOrigin.format(new Date(points[items[0].dataIndex].t)),
            label: (ctx) =>
              ` ${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)} ${unit}`,
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          border: { display: false },
          ticks: {
            color: "#9ca3af",
            font: { size: 10.5 },
            maxTicksLimit: 8,
            maxRotation: 0,
            autoSkip: true,
          },
        },
        y: {
          grace: "8%",
          grid: { color: "#eef0f3" },
          border: { display: false },
          ticks: {
            color: "#9ca3af",
            font: { size: 10.5 },
            callback: (value) => `${value} ${unit}`,
          },
        },
      },
    },
  });
}

function showError(message) {
  const el = $("#error");
  el.textContent = message;
  el.classList.remove("hidden");
}
