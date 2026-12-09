/* DataSentinel AI Frontend Controller (XSS-safe DOM updates, WCAG 2.2 AA interactions) */
(function () {
  "use strict";

  const state = {
    lastReport: null,
    selectedFile: null,
    isDemoActive: false,
    anomalyChart: null,
    forecastChart: null,
  };

  // DOM References
  const uploadForm = document.getElementById("upload-form");
  const fileInput = document.getElementById("csv-file-input");
  const dropzone = document.getElementById("dropzone");
  const dropzoneLabel = document.getElementById("dropzone-label");
  const horizonSelect = document.getElementById("horizon-select");
  const analyzeBtn = document.getElementById("analyze-btn");
  const runDemoBtn = document.getElementById("run-demo-btn");

  const columnSwitcher = document.getElementById("column-switcher");
  const dateColSelect = document.getElementById("date-col-select");
  const targetColSelect = document.getElementById("target-col-select");
  const rerunColumnsBtn = document.getElementById("rerun-columns-btn");

  const statusBanner = document.getElementById("status-banner");
  const errorBanner = document.getElementById("error-banner");
  const systemStatusBadge = document.getElementById("system-status-badge");
  const emptyState = document.getElementById("empty-state");
  const resultsDashboard = document.getElementById("results-dashboard");

  const activeDatasetMeta = document.getElementById("active-dataset-meta");
  const kpiGrid = document.getElementById("kpi-grid");
  const severityFilter = document.getElementById("severity-filter");
  const anomaliesTbody = document.getElementById("anomalies-tbody");
  const modelMetricsTbody = document.getElementById("model-metrics-tbody");
  const validationSplitDesc = document.getElementById("validation-split-desc");
  const qualityStatsGrid = document.getElementById("quality-stats-grid");
  const cleaningActionsList = document.getElementById("cleaning-actions-list");
  const limitationsList = document.getElementById("limitations-list");

  const insightsEngineBadge = document.getElementById("insights-engine-badge");
  const insightsRiskBadge = document.getElementById("insights-risk-badge");
  const insightsSourceNote = document.getElementById("insights-source-note");
  const insightsExecSummary = document.getElementById("insights-exec-summary");
  const insightsForecastOutlook = document.getElementById("insights-forecast-outlook");
  const insightsFindingsList = document.getElementById("insights-findings-list");
  const recommendationsGrid = document.getElementById("recommendations-grid");

  const toggleHistoryTableBtn = document.getElementById("toggle-history-table-btn");
  const historyTableWrap = document.getElementById("history-accessible-table-wrap");
  const historyAccessibleTable = document.getElementById("history-accessible-table");

  const toggleForecastTableBtn = document.getElementById("toggle-forecast-table-btn");
  const forecastTableWrap = document.getElementById("forecast-accessible-table-wrap");
  const forecastAccessibleTable = document.getElementById("forecast-accessible-table");

  const exportMdBtn = document.getElementById("export-md-btn");
  const exportJsonBtn = document.getElementById("export-json-btn");
  const exportCsvBtn = document.getElementById("export-csv-btn");

  function createEl(tag, className, textContent) {
    const el = document.createElement(tag);
    if (className) {
      el.className = className;
    }
    if (textContent !== undefined && textContent !== null) {
      el.textContent = String(textContent);
    }
    return el;
  }

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function showStatus(msg) {
    errorBanner.classList.add("hidden");
    statusBanner.textContent = msg;
    statusBanner.classList.remove("hidden");
  }

  function showError(msg) {
    statusBanner.classList.add("hidden");
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
    systemStatusBadge.textContent = "Action Required";
    systemStatusBadge.className = "pill-badge badge-danger";
  }

  function clearFeedback() {
    statusBanner.classList.add("hidden");
    errorBanner.classList.add("hidden");
  }

  function setLoading(isLoading, labelText) {
    runDemoBtn.disabled = isLoading;
    analyzeBtn.disabled = isLoading || !state.selectedFile;
    rerunColumnsBtn.disabled = isLoading;
    if (isLoading) {
      showStatus(labelText || "Running ML anomaly detection, forecasting, and AI intelligence...");
      systemStatusBadge.textContent = "Processing";
      systemStatusBadge.className = "pill-badge badge-info";
    }
  }

  function badgeClassForSeverity(sev) {
    if (sev === "Critical") return "pill-badge badge-danger";
    if (sev === "High") return "pill-badge badge-warn";
    if (sev === "Medium") return "pill-badge badge-info";
    return "pill-badge badge-success";
  }

  function badgeClassForRisk(risk) {
    if (risk === "Critical") return "pill-badge badge-danger";
    if (risk === "High") return "pill-badge badge-warn";
    if (risk === "Moderate") return "pill-badge badge-info";
    return "pill-badge badge-success";
  }

  function handleSelectedFile(file) {
    clearFeedback();
    if (!file) {
      state.selectedFile = null;
      analyzeBtn.disabled = true;
      dropzoneLabel.textContent = "Choose a .csv file or drag and drop here";
      return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
      state.selectedFile = null;
      analyzeBtn.disabled = true;
      showError("Invalid file type. Only .csv files are accepted.");
      return;
    }
    state.selectedFile = file;
    const kb = Math.max(1, Math.round(file.size / 1024));
    dropzoneLabel.textContent = "Selected: " + file.name + " (" + kb + " KB)";
    analyzeBtn.disabled = false;
  }

  // Dropzone keyboard & drag-drop handlers
  dropzone.addEventListener("click", function () {
    fileInput.click();
  });

  dropzone.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", function () {
    handleSelectedFile(fileInput.files[0] || null);
  });

  dropzone.addEventListener("dragover", function (ev) {
    ev.preventDefault();
    dropzone.classList.add("drag-active");
  });

  dropzone.addEventListener("dragleave", function () {
    dropzone.classList.remove("drag-active");
  });

  dropzone.addEventListener("drop", function (ev) {
    ev.preventDefault();
    dropzone.classList.remove("drag-active");
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files.length > 0) {
      handleSelectedFile(files[0]);
    }
  });

  async function postAnalyze(isDemo, overrideCols) {
    const horizon = horizonSelect.value;
    setLoading(
      true,
      isDemo
        ? "Analyzing synthetic telemetry demo dataset..."
        : "Validating CSV and running ML & AI pipeline..."
    );

    try {
      let response;
      if (isDemo) {
        const body = { horizon: Number(horizon) };
        if (overrideCols) {
          body.date_col = dateColSelect.value;
          body.target_col = targetColSelect.value;
        }
        response = await fetch("/api/demo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      } else {
        if (!state.selectedFile) {
          showError("Please select a CSV file first.");
          return;
        }
        const formData = new FormData();
        formData.append("file", state.selectedFile);
        formData.append("horizon", horizon);
        if (overrideCols) {
          formData.append("date_col", dateColSelect.value);
          formData.append("target_col", targetColSelect.value);
        }
        response = await fetch("/api/analyze", {
          method: "POST",
          body: formData,
        });
      }

      const data = await response.json();
      if (!response.ok) {
        showError(data.error || "Analysis failed. Please verify your CSV input.");
        return;
      }

      state.lastReport = data;
      state.isDemoActive = isDemo;
      renderDashboard(data);
      clearFeedback();
      systemStatusBadge.textContent = "Analysis Complete";
      systemStatusBadge.className = "pill-badge badge-success";
    } catch (_err) {
      showError("Network or server error while running analysis. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  uploadForm.addEventListener("submit", function (ev) {
    ev.preventDefault();
    postAnalyze(false, false);
  });

  runDemoBtn.addEventListener("click", function () {
    postAnalyze(true, false);
  });

  rerunColumnsBtn.addEventListener("click", function () {
    postAnalyze(state.isDemoActive, true);
  });

  severityFilter.addEventListener("change", function () {
    if (state.lastReport) {
      renderAnomalyTable(state.lastReport.anomalies.anomalies, severityFilter.value);
    }
  });

  function renderColumnSwitcher(meta) {
    clearEl(dateColSelect);
    clearEl(targetColSelect);

    meta.available_date_columns.forEach(function (col) {
      const opt = createEl("option", "", col);
      opt.value = col;
      if (col === meta.date_column) opt.selected = true;
      dateColSelect.appendChild(opt);
    });

    meta.available_numeric_columns.forEach(function (col) {
      const opt = createEl("option", "", col);
      opt.value = col;
      if (col === meta.target_column) opt.selected = true;
      targetColSelect.appendChild(opt);
    });

    if (meta.available_numeric_columns.length > 1 || meta.available_date_columns.length > 1) {
      columnSwitcher.classList.remove("hidden");
    } else {
      columnSwitcher.classList.add("hidden");
    }
  }

  function renderKpis(data) {
    clearEl(kpiGrid);
    const stats = data.statistics;
    const qual = data.data_quality;
    const anom = data.anomalies;
    const fc = data.forecast;
    const mlM = fc.metrics.ml_model;
    const rmseImp = fc.metrics.rmse_improvement_vs_naive_pct;

    const cards = [
      {
        label: "Observations",
        value: String(stats.observation_count),
        sub: stats.cadence + " (" + stats.start_date + " to " + stats.end_date + ")",
      },
      {
        label: "Mean / Std Dev",
        value: String(stats.mean),
        sub: "Median " + stats.median + " | SD " + stats.std + " (CV " + stats.cv_pct + "%)",
      },
      {
        label: "Series Trend",
        value: stats.trend_direction,
        sub: (stats.overall_change_pct >= 0 ? "+" : "") + stats.overall_change_pct + "% early-to-late shift",
      },
      {
        label: "Anomalies Flagged",
        value: String(anom.anomaly_count),
        sub: anom.anomaly_rate_pct + "% of points via Isolation Forest",
      },
      {
        label: "Forecast RMSE (MAE)",
        value: mlM.rmse + " (" + mlM.mae + ")",
        sub: (rmseImp >= 0 ? "+" : "") + rmseImp + "% RMSE skill vs naive baseline",
      },
      {
        label: "Data Completeness",
        value: qual.completeness_pct + "%",
        sub: qual.missing_target_values + " missing, " + qual.duplicate_timestamps + " duplicate timestamps",
      },
    ];

    cards.forEach(function (c) {
      const card = createEl("article", "kpi-card");
      card.appendChild(createEl("p", "kpi-label", c.label));
      card.appendChild(createEl("p", "kpi-value", c.value));
      card.appendChild(createEl("p", "kpi-subtext", c.sub));
      kpiGrid.appendChild(card);
    });
  }

  function renderAnomalyChart(data) {
    const canvas = document.getElementById("anomaly-chart");
    const fullTimestamps = data.series.timestamps;
    const fullValues = data.series.values;
    const fullBaseline = data.series.baseline;
    const anomalySet = new Set(data.anomalies.anomaly_indices || []);

    const total = fullValues.length;
    const selected = new Set(anomalySet);
    const bucketSize = Math.max(1, Math.ceil(total / 500));

    if (total > 0) {
      selected.add(0);
      selected.add(total - 1);
    }

    for (let start = 0; start < total; start += bucketSize) {
      const end = Math.min(start + bucketSize, total);
      let min = start;
      let max = start;
      let baseMin = start;
      let baseMax = start;

      for (let i = start + 1; i < end; i++) {
        if (fullValues[i] < fullValues[min]) min = i;
        if (fullValues[i] > fullValues[max]) max = i;
        if (fullBaseline[i] < fullBaseline[baseMin]) baseMin = i;
        if (fullBaseline[i] > fullBaseline[baseMax]) baseMax = i;
      }

      selected.add(min);
      selected.add(max);
      selected.add(baseMin);
      selected.add(baseMax);
    }

    const indices = Array.from(selected).sort(function (a, b) {
      return a - b;
    });

    const timestamps = indices.map(i => fullTimestamps[i]);
    const values = indices.map(i => fullValues[i]);
    const baseline = indices.map(i => fullBaseline[i]);
    const anomalyPoints = indices.map(i =>
      anomalySet.has(i) ? fullValues[i] : null
    );

    canvas.setAttribute(
      "aria-label",
      "Time-series chart of " +
        data.metadata.target_column +
        " across " +
        fullTimestamps.length +
        " observations with " +
        data.anomalies.anomaly_count +
        " flagged anomalies. Displaying " + indices.length + " representative points. Full observations are available in the data table."
    );

    if (state.anomalyChart) {
      state.anomalyChart.destroy();
    }

    if (typeof window.Chart !== "function") {
      return;
    }

    state.anomalyChart = new window.Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels: fullTimestamps,
        datasets: [
          {
            label: data.metadata.target_column,
            data: indices.map((x, i) => ({x, y: values[i]})),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.12)",
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.2,
            fill: true,
          },
          {
            label: "Rolling Baseline",
            data: indices.map((x, i) => ({x, y: baseline[i]})),
            borderColor: "#94a3b8",
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0,
            tension: 0.2,
            fill: false,
          },
          {
            label: "Detected Anomaly",
            data: indices.map((x, i) => ({x, y: anomalyPoints[i]})),
            borderColor: "#f87171",
            backgroundColor: "#ef4444",
            pointRadius: 6,
            pointHoverRadius: 8,
            showLine: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        parsing: false,
        normalized: true,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { color: "#e2e8f0" } },
        },
        scales: {
          x: {
            type: "category",
            ticks: { color: "#94a3b8", maxTicksLimit: 8 },
            grid: { color: "rgba(148, 163, 184, 0.12)" },
          },
          y: {
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.12)" },
          },
        },
      },
    });
  }

  function renderForecastChart(data) {
    const canvas = document.getElementById("forecast-chart");
    const valSeries = data.forecast.validation_series;
    const fcPoints = data.forecast.forecast_points;

    const labels = valSeries.map(function (p) { return p.timestamp; }).concat(
      fcPoints.map(function (p) { return p.timestamp; })
    );

    const actualData = valSeries.map(function (p) { return p.actual; }).concat(
      fcPoints.map(function () { return null; })
    );
    const valPredData = valSeries.map(function (p) { return p.predicted; }).concat(
      fcPoints.map(function () { return null; })
    );
    const forecastData = valSeries.map(function () { return null; }).concat(
      fcPoints.map(function (p) { return p.predicted; })
    );
    const upperData = valSeries.map(function () { return null; }).concat(
      fcPoints.map(function (p) { return p.upper_bound; })
    );
    const lowerData = valSeries.map(function () { return null; }).concat(
      fcPoints.map(function (p) { return p.lower_bound; })
    );

    canvas.setAttribute(
      "aria-label",
      "Forecast chart showing " +
        valSeries.length +
        " chronological validation steps and " +
        fcPoints.length +
        " future predicted steps with estimated uncertainty bounds."
    );

    if (state.forecastChart) {
      state.forecastChart.destroy();
    }

    if (typeof window.Chart !== "function") {
      return;
    }

    state.forecastChart = new window.Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Validation Actual",
            data: actualData,
            borderColor: "#38bdf8",
            borderWidth: 2,
            pointRadius: 2,
            tension: 0.2,
          },
          {
            label: "Validation ML Fit",
            data: valPredData,
            borderColor: "#a78bfa",
            borderDash: [4, 4],
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.2,
          },
          {
            label: "Upper Estimate",
            data: upperData,
            borderColor: "rgba(52, 211, 153, 0.35)",
            backgroundColor: "rgba(52, 211, 153, 0.14)",
            borderWidth: 1,
            pointRadius: 0,
            fill: "+1",
          },
          {
            label: "Lower Estimate",
            data: lowerData,
            borderColor: "rgba(52, 211, 153, 0.35)",
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
          },
          {
            label: "Future Forecast",
            data: forecastData,
            borderColor: "#34d399",
            borderWidth: 2.5,
            pointRadius: 3,
            tension: 0.2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { color: "#e2e8f0" } },
        },
        scales: {
          x: {
            ticks: { color: "#94a3b8", maxTicksLimit: 8 },
            grid: { color: "rgba(148, 163, 184, 0.12)" },
          },
          y: {
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.12)" },
          },
        },
      },
    });
  }

  function renderAccessibleChartTables(data) {
    // 1. Historical + Anomaly accessible table
    clearEl(historyAccessibleTable);
    const hHead = createEl("thead");
    const hRow = createEl("tr");
    ["Timestamp", "Observed Value", "Rolling Baseline", "Status"].forEach(function (col) {
      const th = createEl("th", "", col);
      th.scope = "col";
      hRow.appendChild(th);
    });
    hHead.appendChild(hRow);
    historyAccessibleTable.appendChild(hHead);

    const hBody = createEl("tbody");
    const anomIdx = new Set(data.anomalies.anomaly_indices || []);
    const tsList = data.series.timestamps;
    const valList = data.series.values;
    const baseList = data.series.baseline;
    const impList = data.series.is_imputed;

    const pageSize = 100;
    const totalPages = Math.max(1, Math.ceil(tsList.length / pageSize));
    let currentPage = 0;

    const oldControls = document.getElementById("history-pagination");
    if (oldControls) oldControls.remove();

    const controls = createEl("div");
    controls.id = "history-pagination";
    controls.className = "card-header-row";
    controls.setAttribute("role", "group");
    controls.setAttribute("aria-label", "History table pagination");

    const previousBtn = createEl("button", "btn btn-ghost", "Previous");
    const nextBtn = createEl("button", "btn btn-ghost", "Next");
    const pageStatus = createEl("span");

    previousBtn.type = "button";
    nextBtn.type = "button";

    previousBtn.setAttribute("aria-controls", "history-accessible-table");
    nextBtn.setAttribute("aria-controls", "history-accessible-table");
    pageStatus.setAttribute("aria-live", "polite");
    pageStatus.setAttribute("aria-atomic", "true");

    function renderHistoryPage() {
      clearEl(hBody);

      const start = currentPage * pageSize;
      const end = Math.min(start + pageSize, tsList.length);
      const fragment = document.createDocumentFragment();

      for (let idx = start; idx < end; idx++) {
        const tr = createEl("tr");
        tr.appendChild(createEl("td", "", tsList[idx]));
        tr.appendChild(createEl("td", "", valList[idx]));
        tr.appendChild(createEl("td", "", baseList[idx]));

        const status = anomIdx.has(idx)
          ? "Anomaly"
          : impList[idx] ? "Imputed" : "Normal";

        tr.appendChild(createEl("td", "", status));
        fragment.appendChild(tr);
      }

      hBody.appendChild(fragment);

      pageStatus.textContent =
        " Rows " + (tsList.length ? start + 1 : 0) +
        "-" + end + " of " + tsList.length +
        " | Page " + (currentPage + 1) + " of " + totalPages + " ";

      previousBtn.disabled = currentPage === 0;
      nextBtn.disabled = currentPage >= totalPages - 1;
    }

    previousBtn.addEventListener("click", function () {
      if (currentPage > 0) {
        currentPage--;
        renderHistoryPage();
        if (previousBtn.disabled) nextBtn.focus();
      }
    });

    nextBtn.addEventListener("click", function () {
      if (currentPage < totalPages - 1) {
        currentPage++;
        renderHistoryPage();
        if (nextBtn.disabled) previousBtn.focus();
      }
    });

    controls.appendChild(previousBtn);
    controls.appendChild(pageStatus);
    controls.appendChild(nextBtn);

    historyAccessibleTable.appendChild(hBody);
    historyAccessibleTable.before(controls);

    renderHistoryPage();

    // 2. Validation + Forecast accessible table
    clearEl(forecastAccessibleTable);
    const fHead = createEl("thead");
    const fRow = createEl("tr");
    ["Phase", "Timestamp", "Actual / Predicted", "Lower Estimate", "Upper Estimate"].forEach(function (col) {
      const th = createEl("th", "", col);
      th.scope = "col";
      fRow.appendChild(th);
    });
    fHead.appendChild(fRow);
    forecastAccessibleTable.appendChild(fHead);

    const fBody = createEl("tbody");
    data.forecast.validation_series.forEach(function (pt) {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "", "Validation"));
      tr.appendChild(createEl("td", "", pt.timestamp));
      tr.appendChild(createEl("td", "", pt.actual + " (Pred: " + pt.predicted + ")"));
      tr.appendChild(createEl("td", "", "-"));
      tr.appendChild(createEl("td", "", "-"));
      fBody.appendChild(tr);
    });
    data.forecast.forecast_points.forEach(function (pt) {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "", "Forecast +" + pt.step));
      tr.appendChild(createEl("td", "", pt.timestamp));
      tr.appendChild(createEl("td", "", pt.predicted));
      tr.appendChild(createEl("td", "", pt.lower_bound));
      tr.appendChild(createEl("td", "", pt.upper_bound));
      fBody.appendChild(tr);
    });
    forecastAccessibleTable.appendChild(fBody);
  }

  function renderInsights(insights) {
    insightsEngineBadge.textContent = insights.gemini_available
      ? "Powered by Google Gemini"
      : "Rule-Based Fallback Engine";
    insightsEngineBadge.className = insights.gemini_available
      ? "pill-badge badge-success"
      : "pill-badge badge-warn";

    insightsRiskBadge.textContent = "Risk: " + insights.risk_level;
    insightsRiskBadge.className = badgeClassForRisk(insights.risk_level);

    insightsSourceNote.textContent = insights.status_note;
    insightsExecSummary.textContent = insights.executive_summary;
    insightsForecastOutlook.textContent = insights.forecast_outlook;

    clearEl(insightsFindingsList);
    insights.key_findings.forEach(function (finding) {
      insightsFindingsList.appendChild(createEl("li", "", finding));
    });

    clearEl(recommendationsGrid);
    insights.recommendations.forEach(function (rec) {
      const card = createEl("article", "rec-card");
      const top = createEl("div", "rec-card-top");
      top.appendChild(createEl("h4", "rec-title", rec.title));
      top.appendChild(createEl("span", badgeClassForSeverity(rec.priority === "High" ? "High" : rec.priority === "Medium" ? "Medium" : "Low"), rec.priority));
      card.appendChild(top);
      card.appendChild(createEl("p", "rec-action", rec.action));
      card.appendChild(createEl("p", "rec-rationale", "Rationale: " + rec.rationale));
      recommendationsGrid.appendChild(card);
    });
  }

  function renderModelMetrics(fc) {
    validationSplitDesc.textContent =
      "Strict chronological split: " +
      fc.train_size +
      " training observations evaluated out-of-sample on the final " +
      fc.validation_size +
      " observations (" +
      fc.model_name +
      ").";

    clearEl(modelMetricsTbody);
    const rows = [
      { name: "DataSentinel ML Forecaster", m: fc.metrics.ml_model },
      { name: "Naive Persistence Baseline", m: fc.metrics.naive_baseline },
      { name: "7-Step Moving Average Baseline", m: fc.metrics.moving_avg_baseline },
    ];

    rows.forEach(function (item) {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "", item.name));
      tr.appendChild(createEl("td", "", item.m.mae));
      tr.appendChild(createEl("td", "", item.m.rmse));
      tr.appendChild(createEl("td", "", item.m.mape_pct + "%"));
      modelMetricsTbody.appendChild(tr);
    });
  }

  function renderQualityAndStats(qual, stats) {
    clearEl(qualityStatsGrid);
    const pairs = [
      ["Raw Rows", qual.raw_rows],
      ["Cleaned Rows", qual.cleaned_rows],
      ["Missing Target", qual.missing_target_values + " (" + qual.missing_target_pct + "%)"],
      ["Duplicate TS", qual.duplicate_timestamps],
      ["Exact Dup Rows", qual.exact_duplicate_rows],
      ["Min / Max", stats.min + " / " + stats.max],
      ["IQR (Q1–Q3)", stats.iqr + " (" + stats.q1 + "–" + stats.q3 + ")"],
      ["Skew / Kurtosis", stats.skewness + " / " + stats.kurtosis],
      ["Lag-1 / Lag-7 AC", stats.lag1_autocorr + " / " + stats.lag7_autocorr],
    ];

    pairs.forEach(function (pair) {
      const box = createEl("div", "kv-item");
      box.appendChild(createEl("span", "kv-key", pair[0]));
      box.appendChild(createEl("span", "kv-val", pair[1]));
      qualityStatsGrid.appendChild(box);
    });

    clearEl(cleaningActionsList);
    qual.cleaning_actions.forEach(function (act) {
      cleaningActionsList.appendChild(createEl("li", "", act));
    });
  }

  function renderAnomalyTable(anomalies, filterVal) {
    clearEl(anomaliesTbody);
    const filtered = anomalies.filter(function (a) {
      return filterVal === "ALL" || a.severity === filterVal;
    });

    if (filtered.length === 0) {
      const tr = createEl("tr");
      const td = createEl("td", "wrap-cell", "No anomalies match the selected filter.");
      td.colSpan = 7;
      tr.appendChild(td);
      anomaliesTbody.appendChild(tr);
      return;
    }

    filtered.forEach(function (a) {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "", a.timestamp));
      tr.appendChild(createEl("td", "", a.value));
      tr.appendChild(createEl("td", "", a.expected_value));
      tr.appendChild(createEl("td", "", (a.deviation_pct >= 0 ? "+" : "") + a.deviation_pct + "%"));
      tr.appendChild(createEl("td", "", (a.z_score >= 0 ? "+" : "") + a.z_score + "σ"));

      const sevTd = createEl("td");
      sevTd.appendChild(createEl("span", badgeClassForSeverity(a.severity), a.severity));
      tr.appendChild(sevTd);

      tr.appendChild(createEl("td", "wrap-cell", a.reason));
      anomaliesTbody.appendChild(tr);
    });
  }

  function renderLimitations(limitations) {
    clearEl(limitationsList);
    limitations.forEach(function (lim) {
      limitationsList.appendChild(createEl("li", "", lim));
    });
  }

  function renderDashboard(data) {
    emptyState.classList.add("hidden");
    resultsDashboard.classList.remove("hidden");

    activeDatasetMeta.textContent =
      "Dataset: " +
      data.metadata.dataset_name +
      " | Target: " +
      data.metadata.target_column +
      " | Time Column: " +
      data.metadata.date_column +
      " | Horizon: " +
      data.forecast.horizon_steps +
      " steps";

    renderColumnSwitcher(data.metadata);
    renderKpis(data);
    renderAnomalyChart(data);
    renderForecastChart(data);
    renderAccessibleChartTables(data);
    renderInsights(data.insights);
    renderModelMetrics(data.forecast);
    renderQualityAndStats(data.data_quality, data.statistics);
    severityFilter.value = "ALL";
    renderAnomalyTable(data.anomalies.anomalies, "ALL");
    renderLimitations(data.forecast.limitations);
  }

  // Accessible chart table toggles
  function wireTableToggle(btn, wrap) {
    btn.addEventListener("click", function () {
      const isHidden = wrap.classList.contains("hidden");
      wrap.classList.toggle("hidden", !isHidden);
      btn.setAttribute("aria-expanded", String(isHidden));
      btn.textContent = isHidden ? "Hide Data Table" : "Show Data Table";
    });
  }

  wireTableToggle(toggleHistoryTableBtn, historyTableWrap);
  wireTableToggle(toggleForecastTableBtn, forecastTableWrap);

  // Report Downloads
  async function downloadReport(fmt, ext) {
    if (!state.lastReport) return;
    try {
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format: fmt,
          report_data: state.lastReport,
        }),
      });
      if (!response.ok) {
        const err = await response.json();
        showError(err.error || "Unable to export report.");
        return;
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "datasentinel_report." + ext;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (_err) {
      showError("Failed to download report.");
    }
  }

  exportMdBtn.addEventListener("click", function () {
    downloadReport("markdown", "md");
  });
  exportJsonBtn.addEventListener("click", function () {
    downloadReport("json", "json");
  });
  exportCsvBtn.addEventListener("click", function () {
    downloadReport("csv", "csv");
  });
})();
