const EXAMPLES = {
  spam:
    "Subject: CONGRATULATIONS! You are our lucky WINNER!\n\n" +
    "Claim your FREE $1,000 gift card prize today! Limited time offer — " +
    "reply WIN or visit http://promo-rewards-example.com now!!!",
  phishing:
    "Subject: URGENT: Your Bank Account Has Been Suspended\n\n" +
    "Dear Customer, unusual login activity was detected on your account. " +
    "Click https://secure-verify-example.com/login immediately to verify your " +
    "password and avoid permanent suspension.",
  ham:
    "Subject: Project sync notes & lunch tomorrow\n\n" +
    "Hi Alex,\n" +
    "Thanks for sending over the Q3 timeline earlier. Let's meet at 10:30 AM " +
    "in Room 4B to review the slides, and grab lunch afterward if you're free.\n" +
    "Best,\nJordan",
};

const STORAGE_KEY = "spam_detector_api_url";

const apiUrlInput = document.getElementById("apiUrlInput");
const saveApiBtn = document.getElementById("saveApiBtn");
const apiStatus = document.getElementById("apiStatus");
const apiStatusText = document.getElementById("apiStatusText");
const emailText = document.getElementById("emailText");
const checkBtn = document.getElementById("checkBtn");
const fileInput = document.getElementById("fileInput");
const fileLabel = document.getElementById("fileLabel");
const checkFileBtn = document.getElementById("checkFileBtn");
const errorBox = document.getElementById("errorBox");
const resultSection = document.getElementById("resultSection");
const resultBanner = document.getElementById("resultBanner");
const resultLabel = document.getElementById("resultLabel");
const resultMeta = document.getElementById("resultMeta");
const resultConfidence = document.getElementById("resultConfidence");
const confidenceBar = document.getElementById("confidenceBar");
const fileDetails = document.getElementById("fileDetails");
const fileSubject = document.getElementById("fileSubject");
const signalsList = document.getElementById("signalsList");
const metricUrls = document.getElementById("metricUrls");
const metricCaps = document.getElementById("metricCaps");
const metricExcl = document.getElementById("metricExcl");
const metricDollar = document.getElementById("metricDollar");
const keywordsCaption = document.getElementById("keywordsCaption");

function normalizeBaseUrl(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

function getApiBaseUrl() {
  const saved = localStorage.getItem(STORAGE_KEY);
  const fallback = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) || "http://127.0.0.1:8000";
  return normalizeBaseUrl(saved || fallback);
}

function getSelectedModel() {
  const checked = document.querySelector('input[name="modelChoice"]:checked');
  return checked ? checked.value : "Naive Bayes";
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
}

async function checkBackendHealth() {
  const baseUrl = getApiBaseUrl();
  apiStatus.classList.remove("online", "offline");
  apiStatusText.textContent = "Checking backend...";

  try {
    const res = await fetch(`${baseUrl}/health`, { method: "GET" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.status === "ok" && data.models_loaded) {
      apiStatus.classList.add("online");
      apiStatusText.textContent = "Backend connected";
      return true;
    }
    throw new Error("Models not loaded");
  } catch (err) {
    apiStatus.classList.add("offline");
    apiStatusText.textContent = "Backend unreachable";
    return false;
  }
}

function renderResult(data) {
  const isSpam = data.prediction === 1;
  const pct = (data.confidence * 100).toFixed(1) + "%";

  resultBanner.classList.remove("spam", "ham");
  resultBanner.classList.add(isSpam ? "spam" : "ham");
  resultLabel.textContent = isSpam ? "SPAM" : "NOT SPAM (Ham)";
  resultMeta.textContent = `Predicted by ${data.model}`;
  resultConfidence.textContent = pct;

  confidenceBar.classList.remove("spam", "ham");
  confidenceBar.classList.add(isSpam ? "spam" : "ham");
  confidenceBar.style.width = `${Math.min(Math.max(data.confidence * 100, 0), 100)}%`;

  if (data.subject) {
    fileSubject.textContent = data.subject;
    fileDetails.classList.remove("hidden");
  } else {
    fileDetails.classList.add("hidden");
  }

  signalsList.innerHTML = "";
  const signals = data.suspicious_signals || [];
  if (signals.length > 0) {
    for (const sig of signals) {
      const li = document.createElement("li");
      li.className = "warn";
      li.textContent = sig;
      signalsList.appendChild(li);
    }
  } else {
    const li = document.createElement("li");
    li.className = "clean";
    li.textContent = "No heuristic phishing or promotional signals detected.";
    signalsList.appendChild(li);
  }

  const sf = data.surface_features || {};
  metricUrls.textContent = sf.url_count ?? 0;
  metricCaps.textContent = `${((sf.uppercase_ratio ?? 0) * 100).toFixed(1)}%`;
  metricExcl.textContent = sf.exclamation_count ?? 0;
  metricDollar.textContent = sf.dollar_count ?? 0;

  const kwFlags = sf.keyword_flags || {};
  const matched = Object.keys(kwFlags).filter((k) => kwFlags[k]);
  keywordsCaption.textContent =
    "Matched suspicious keywords: " + (matched.length ? matched.join(", ") : "None");

  resultSection.classList.remove("hidden");
}

saveApiBtn.addEventListener("click", async () => {
  const cleaned = normalizeBaseUrl(apiUrlInput.value);
  if (!cleaned) {
    showError("Please enter a valid Render backend URL.");
    return;
  }
  hideError();
  localStorage.setItem(STORAGE_KEY, cleaned);
  await checkBackendHealth();
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    hideError();
  });
});

document.querySelectorAll("[data-example]").forEach((btn) => {
  btn.addEventListener("click", () => {
    emailText.value = EXAMPLES[btn.dataset.example] || "";
    hideError();
  });
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  fileLabel.textContent = file ? `Selected: ${file.name}` : "Choose a .eml or .txt email file";
});

checkBtn.addEventListener("click", async () => {
  hideError();
  const text = emailText.value.trim();
  if (!text) {
    showError("Please enter or select an email message before checking.");
    return;
  }

  checkBtn.disabled = true;
  checkBtn.textContent = "Checking...";
  try {
    const res = await fetch(`${getApiBaseUrl()}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model: getSelectedModel() }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    renderResult(data);
  } catch (err) {
    showError(`Prediction failed: ${err.message}. Check your Render backend URL.`);
  } finally {
    checkBtn.disabled = false;
    checkBtn.textContent = "Check Email";
  }
});

checkFileBtn.addEventListener("click", async () => {
  hideError();
  const file = fileInput.files && fileInput.files[0];
  if (!file) {
    showError("Please choose a .eml or .txt file first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("model", getSelectedModel());

  checkFileBtn.disabled = true;
  checkFileBtn.textContent = "Uploading & Checking...";
  try {
    const res = await fetch(`${getApiBaseUrl()}/predict-file`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
    renderResult(data);
  } catch (err) {
    showError(`File prediction failed: ${err.message}. Check your Render backend URL.`);
  } finally {
    checkFileBtn.disabled = false;
    checkFileBtn.textContent = "Upload & Check File";
  }
});

apiUrlInput.value = getApiBaseUrl();
checkBackendHealth();
