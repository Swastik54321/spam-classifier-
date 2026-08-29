// Auto-detect backend API URL (supports both hosted web server and local file:// preview)
const API_BASE = window.location.protocol.startsWith("http")
  ? ""
  : "http://127.0.0.1:5000";

const messageInput = document.getElementById("messageInput");
const scanBtn = document.getElementById("scanBtn");
const scanBtnLabel = document.getElementById("scanBtnLabel");
const errorMsg = document.getElementById("errorMsg");

const verdictEmpty = document.getElementById("verdictEmpty");
const verdictResult = document.getElementById("verdictResult");
const verdictTag = document.getElementById("verdictTag");
const confidenceValue = document.getElementById("confidenceValue");
const fillHam = document.getElementById("fillHam");
const fillSpam = document.getElementById("fillSpam");
const hamPct = document.getElementById("hamPct");
const spamPct = document.getElementById("spamPct");
const scannedText = document.getElementById("scannedText");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

const SPAM_SAMPLE = "Congratulations! You've won a $1000 gift card. Click here to claim now before it expires!";
const HAM_SAMPLE = "Hey, are we still on for lunch tomorrow? Let me know what time works.";

// ---- Health check on load ----
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      statusDot.classList.remove("offline");
      statusDot.classList.add("online");
      statusText.textContent = "engine online";
    } else {
      statusDot.classList.remove("online");
      statusDot.classList.add("offline");
      statusText.textContent = "model not loaded";
    }
  } catch (err) {
    statusDot.classList.remove("online");
    statusDot.classList.add("offline");
    statusText.textContent = "backend unreachable";
  }
}

// ---- Scan / predict ----
async function scanMessage() {
  const message = messageInput.value.trim();
  errorMsg.hidden = true;

  if (!message) {
    errorMsg.textContent = "Type or paste a message first.";
    errorMsg.hidden = false;
    return;
  }

  scanBtn.disabled = true;
  scanBtnLabel.textContent = "Scanning…";

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    renderResult(data);
  } catch (err) {
    errorMsg.textContent = err.message.includes("fetch")
      ? "Can't reach the backend. Make sure the server is running."
      : err.message;
    errorMsg.hidden = false;
  } finally {
    scanBtn.disabled = false;
    scanBtnLabel.textContent = "Scan message";
  }
}

function renderResult(data) {
  verdictEmpty.hidden = true;
  verdictResult.hidden = false;

  verdictTag.textContent = data.prediction.toUpperCase();
  verdictTag.className = "verdict-tag " + (data.prediction === "spam" ? "spam" : "ham");

  confidenceValue.textContent = data.confidence;
  fillHam.style.width = data.ham_probability + "%";
  fillSpam.style.width = data.spam_probability + "%";
  hamPct.textContent = data.ham_probability + "%";
  spamPct.textContent = data.spam_probability + "%";

  scannedText.textContent = data.message;
}

// ---- Event listeners ----
scanBtn.addEventListener("click", scanMessage);

messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
    scanMessage();
  }
});

document.getElementById("sampleSpamBtn").addEventListener("click", () => {
  messageInput.value = SPAM_SAMPLE;
  messageInput.focus();
});

document.getElementById("sampleHamBtn").addEventListener("click", () => {
  messageInput.value = HAM_SAMPLE;
  messageInput.focus();
});

checkHealth();
