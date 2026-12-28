const newsText = document.getElementById("newsText");
const modelSelect = document.getElementById("modelSelect");
const charCount = document.getElementById("charCount");
const result = document.getElementById("result");

const checkButton = document.getElementById("checkButton");
const compareButton = document.getElementById("compareButton");
const clearButton = document.getElementById("clearButton");

const modelNames = {
    logistic_regression: "Logistic Regression",
    linear_svm: "Linear SVM",
    random_forest: "Random Forest"
};

function showMessage(message, type = "placeholder") {

    const paragraph = document.createElement("p");

    paragraph.className = type;
    paragraph.textContent = message;

    result.replaceChildren(paragraph);
}

function resetResult() {
    showMessage("Your results will appear here.");
}

function updateText() {

    charCount.textContent =
        newsText.value.length + " characters";

    resetResult();
}

newsText.addEventListener("input", updateText);

modelSelect.addEventListener("change", resetResult);

clearButton.addEventListener("click", () => {

    newsText.value = "";

    updateText();

    newsText.focus();
});

async function predict(text, model) {

    const response = await fetch("/predict", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            text: text,
            model: model
        })
    });

    const data = await response.json();

    if (!response.ok) {

        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : "Prediction failed."
        );
    }

    return data;
}

function displayResults(predictions) {

    const table = document.createElement("table");

    table.className = "result-table";

    table.innerHTML = `
        <thead>
            <tr>
                <th>Model</th>
                <th>Prediction</th>
            </tr>
        </thead>
    `;

    const tbody = document.createElement("tbody");

    for (const data of predictions) {

        const row = document.createElement("tr");

        const modelCell = document.createElement("td");
        const predictionCell = document.createElement("td");

        const badge = document.createElement("span");

        modelCell.textContent = modelNames[data.model];

        badge.textContent = data.prediction;

        badge.className = "prediction " +
            (data.prediction === "Fake News"
                ? "fake"
                : "real");

        predictionCell.append(badge);

        row.append(modelCell, predictionCell);

        tbody.append(row);
    }

    table.append(tbody);

    result.replaceChildren(table);

    if (predictions.length === 3) {

        const fakeCount = predictions.filter(
            item => item.prediction === "Fake News"
        ).length;

        const summary = document.createElement("p");

        summary.className = "summary";

        summary.textContent =
            fakeCount === 0 || fakeCount === 3
                ? "All three models agree."
                : "Models disagree: " + fakeCount +
                  " fake, " + (3 - fakeCount) + " real.";

        result.append(summary);
    }
}

async function analyze(compareAll) {

    const text = newsText.value.trim();

    if (!text) {
        showMessage("Please enter a news article.", "error");
        return;
    }

    const controls = [
        newsText,
        modelSelect,
        checkButton,
        compareButton,
        clearButton
    ];

    controls.forEach(
        control => control.disabled = true
    );

    showMessage("Analyzing article...");

    try {

        const predictions = [];

        const models = compareAll
            ? Object.keys(modelNames)
            : [modelSelect.value];

        for (const model of models) {

            const prediction = await predict(text, model);

            predictions.push(prediction);
        }

        displayResults(predictions);

    } catch (error) {

        showMessage(
            error.message || "Unable to connect to the server.",
            "error"
        );

    } finally {

        controls.forEach(
            control => control.disabled = false
        );
    }
}

checkButton.addEventListener("click", () => {
    analyze(false);
});

compareButton.addEventListener("click", () => {
    analyze(true);
});