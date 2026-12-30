/* ==========================================================================
   AI Crop Recommendation System - frontend behaviour
   - Loading overlay + client-side validation on the predict form
   - "Fill sample values" helper
   - Prediction history stored in the browser (localStorage)
   ========================================================================== */

(function () {
  "use strict";

  const HISTORY_KEY = "crop_prediction_history";
  const HISTORY_LIMIT = 10;

  /* ----- Predict page: validation + loading overlay ---------------------- */
  const form = document.getElementById("predict-form");
  if (form) {
    const overlay = document.getElementById("loading-overlay");

    form.addEventListener("submit", function (event) {
      // Use the browser's native constraint validation as a first line.
      if (!form.checkValidity()) {
        event.preventDefault();
        event.stopPropagation();
        form.classList.add("was-validated");
        return;
      }
      // Valid -> show the loading overlay while the page navigates.
      if (overlay) {
        overlay.classList.remove("d-none");
      }
    });

    // "Fill sample values" button (a known rice-friendly example).
    const sampleBtn = document.getElementById("sample-btn");
    if (sampleBtn) {
      const sample = {
        N: 90, P: 42, K: 43, temperature: 20.9,
        humidity: 82, ph: 6.5, rainfall: 202.9
      };
      sampleBtn.addEventListener("click", function () {
        Object.keys(sample).forEach(function (key) {
          const input = document.getElementById(key);
          if (input) input.value = sample[key];
        });
      });
    }
  }

  /* ----- Result page: save + render prediction history ------------------- */
  const dataTag = document.getElementById("prediction-data");
  if (dataTag) {
    let record = null;
    try {
      record = JSON.parse(dataTag.textContent);
    } catch (e) {
      record = null;
    }
    if (record) {
      record.timestamp = new Date().toISOString();
      saveToHistory(record);
    }
    renderHistory();

    const clearBtn = document.getElementById("clear-history-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", function () {
        localStorage.removeItem(HISTORY_KEY);
        renderHistory();
      });
    }
  }

  function readHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
    } catch (e) {
      return [];
    }
  }

  function saveToHistory(record) {
    const history = readHistory();
    history.unshift(record);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, HISTORY_LIMIT)));
  }

  function renderHistory() {
    const section = document.getElementById("history-section");
    const body = document.getElementById("history-body");
    if (!section || !body) return;

    const history = readHistory();
    if (history.length === 0) {
      section.hidden = true;
      return;
    }

    section.hidden = false;
    body.innerHTML = "";
    history.forEach(function (item) {
      const i = item.inputs || {};
      const when = item.timestamp
        ? new Date(item.timestamp).toLocaleString()
        : "-";
      const cells = [
        when, item.crop,
        i.N, i.P, i.K, i.temperature, i.humidity, i.ph, i.rainfall
      ];
      const tr = document.createElement("tr");
      cells.forEach(function (value) {
        const td = document.createElement("td");
        td.textContent = value !== undefined && value !== null ? value : "-";
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }
})();
