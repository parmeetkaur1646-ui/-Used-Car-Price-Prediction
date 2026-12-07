/* script.js - works on all pages. Each part checks that its elements exist first. */

// ---------- Small helpers ----------
function $(id) { return document.getElementById(id); }

function fillSelect(select, items, placeholder) {
  select.innerHTML = "";
  const first = document.createElement("option");
  first.value = "";
  first.textContent = placeholder;
  select.appendChild(first);
  items.forEach(function (item) {
    const option = document.createElement("option");
    option.value = item;
    option.textContent = item;
    select.appendChild(option);
  });
}

function showMessage(text) {
  const box = $("message");
  box.textContent = text;
  box.classList.remove("hidden");
}

function hideMessage() {
  $("message").classList.add("hidden");
}

// ---------- Mobile sidebar button ----------
if ($("menu-button")) {
  $("menu-button").addEventListener("click", function () {
    $("sidebar").classList.toggle("open");
  });
}

// ---------- Predict page ----------
if ($("predict-form")) {
  const fieldIds = ["brand", "model", "year", "km_driven", "fuel", "transmission", "accident"];

  // Load dropdown values from the Flask API
  fetch("/api/options")
    .then(function (response) { return response.json().then(function (data) { return { ok: response.ok, data: data }; }); })
    .then(function (result) {
      if (!result.ok) { showMessage(result.data.error); return; }
      fillSelect($("brand"), result.data.brands, "Select brand");
      fillSelect($("year"), result.data.years, "Select year");
      fillSelect($("fuel"), result.data.fuels, "Select fuel");
      fillSelect($("transmission"), result.data.transmissions, "Select transmission");
      fillSelect($("accident"), result.data.accidents, "Select accident history");
    })
    .catch(function () { showMessage("Could not reach the server. Is app.py running?"); });

  // When the brand changes, load only that brand's models
  $("brand").addEventListener("change", function () {
    const brand = $("brand").value;
    if (brand === "") { fillSelect($("model"), [], "Select brand first"); return; }
    fetch("/api/models/" + encodeURIComponent(brand))
      .then(function (response) { return response.json(); })
      .then(function (models) { fillSelect($("model"), models, "Select model"); });
  });

  // Submit the form
  $("predict-form").addEventListener("submit", function (event) {
    event.preventDefault();
    hideMessage();

    // Collect the values and check that nothing is empty
    const values = {};
    let emptyField = false;
    fieldIds.forEach(function (id) {
      values[id] = $(id).value.trim();
      const empty = values[id] === "";
      $(id).classList.toggle("field-error", empty);
      if (empty) { emptyField = true; }
    });
    if (emptyField) { showMessage("Please fill all fields before making a prediction!"); return; }

    if (Number(values.km_driven) < 0 || Number(values.km_driven) > 1000000) {
      $("km_driven").classList.add("field-error");
      showMessage("Kilometers driven must be between 0 and 1,000,000.");
      return;
    }

    // Send to Flask and wait for the model's answer
    const button = $("predict-button");
    button.disabled = true;
    button.textContent = "Predicting...";

    fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values)
    })
      .then(function (response) { return response.json().then(function (data) { return { ok: response.ok, data: data }; }); })
      .then(function (result) {
        if (!result.ok) { showMessage(result.data.error); return; }
        $("r-brand").textContent = values.brand;
        $("r-model").textContent = values.model;
        $("r-year").textContent = values.year;
        $("r-km").textContent = values.km_driven;
        $("r-fuel").textContent = values.fuel;
        $("r-transmission").textContent = values.transmission;
        $("r-accident").textContent = values.accident;
        $("r-price").textContent = result.data.price_text;
        $("form-view").classList.add("hidden");
        $("result-view").classList.remove("hidden");
      })
      .catch(function () { showMessage("Could not reach the server. Is app.py running?"); })
      .finally(function () {
        button.disabled = false;
        button.innerHTML = '<i class="fa-solid fa-chart-simple"></i> Predict Price';
      });
  });

  // Result buttons
  $("another-button").addEventListener("click", function () {
    $("result-view").classList.add("hidden");
    $("form-view").classList.remove("hidden");
    $("predict-form").reset();
    fillSelect($("model"), [], "Select brand first");
    hideMessage();
  });
  $("print-button").addEventListener("click", function () { window.print(); });
}

// ---------- Dataset page ----------
if ($("dataset-body")) {
  let page = 1;
  let totalPages = 1;

  function loadRows() {
    const search = $("dataset-search").value;
    fetch("/api/dataset?page=" + page + "&q=" + encodeURIComponent(search))
      .then(function (response) { return response.json().then(function (data) { return { ok: response.ok, data: data }; }); })
      .then(function (result) {
        const body = $("dataset-body");
        if (!result.ok) {
          body.innerHTML = '<tr><td colspan="8">' + result.data.error + "</td></tr>";
          return;
        }
        page = result.data.page;
        totalPages = result.data.total_pages;
        if (result.data.rows.length === 0) {
          body.innerHTML = '<tr><td colspan="8">No cars match your search.</td></tr>';
        } else {
          body.innerHTML = "";
          result.data.rows.forEach(function (row) {
            const tr = document.createElement("tr");
            row.forEach(function (cell) {
              const td = document.createElement("td");
              td.textContent = cell;
              tr.appendChild(td);
            });
            body.appendChild(tr);
          });
        }
        $("page-info").textContent = "Page " + page + " of " + totalPages + " (" + result.data.total + " cars)";
        $("prev-page").disabled = page <= 1;
        $("next-page").disabled = page >= totalPages;
      });
  }

  $("prev-page").addEventListener("click", function () { page = page - 1; loadRows(); });
  $("next-page").addEventListener("click", function () { page = page + 1; loadRows(); });
  $("dataset-search").addEventListener("input", function () { page = 1; loadRows(); });
  loadRows();
}
