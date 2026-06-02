const API_BASE = window.API_BASE || "http://localhost:8000";
let documentId = null;
let isStreaming = false;

// ─── Elements ────────────────────────────────────────────
const uploadZone   = document.getElementById("uploadZone");
const uploadTrigger = document.getElementById("uploadTrigger");
const pdfInput     = document.getElementById("pdfInput");
const statusDot    = document.getElementById("statusDot");
const statusText   = document.getElementById("statusText");
const messagesEl   = document.getElementById("messages");
const emptyState   = document.getElementById("emptyState");
const questionEl   = document.getElementById("question");
const askBtn       = document.getElementById("askBtn");

// ─── Upload ───────────────────────────────────────────────
uploadTrigger.onclick = () => pdfInput.click();

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("drag-over");
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file?.type === "application/pdf") handleUpload(file);
});

pdfInput.onchange = () => {
  if (pdfInput.files[0]) handleUpload(pdfInput.files[0]);
};

async function handleUpload(file) {
  setStatus("loading", `Indexing ${file.name}…`);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
    const data = await res.json();
    documentId = data.document_id;
    setStatus("ready", `${file.name} · ${data.chunks_ingested} chunks`);
  } catch {
    setStatus("", "Upload failed. Try again.");
  }
}

function setStatus(state, text) {
  statusDot.className = "status-dot" + (state ? ` ${state}` : "");
  statusText.textContent = text;
}

// ─── Messaging ────────────────────────────────────────────
function appendMessage(role) {
  if (emptyState) emptyState.remove();

  const msg = document.createElement("div");
  msg.className = `message ${role}`;
  msg.innerHTML = `
    <div class="message-role">${role === "user" ? "You" : "Assistant"}</div>
    <div class="message-content"></div>
  `;
  messagesEl.appendChild(msg);
  return msg.querySelector(".message-content");
}

function appendSources(sources) {
  if (!sources?.length) return;
  const last = messagesEl.querySelector(".message.assistant:last-child");
  if (!last) return;

  const sourcesEl = document.createElement("div");
  sourcesEl.className = "sources";

  const seen = new Set();
  sources.forEach(({ page, source }) => {
    const key = `${source}-${page}`;
    if (seen.has(key)) return;
    seen.add(key);
    const tag = document.createElement("span");
    tag.className = "source-tag";
    tag.textContent = page != null ? `p.${page}` : source || "source";
    sourcesEl.appendChild(tag);
  });

  last.appendChild(sourcesEl);
}

function scrollBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

// ─── Ask ──────────────────────────────────────────────────
askBtn.onclick = sendQuestion;

questionEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion();
  }
});

// Auto-resize textarea
questionEl.addEventListener("input", () => {
  questionEl.style.height = "auto";
  questionEl.style.height = Math.min(questionEl.scrollHeight, 160) + "px";
});

async function sendQuestion() {
  const question = questionEl.value.trim();
  if (!question || isStreaming) return;

  isStreaming = true;
  askBtn.disabled = true;
  questionEl.value = "";
  questionEl.style.height = "auto";

  appendMessage("user").textContent = question;

  const contentEl = appendMessage("assistant");
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  contentEl.appendChild(cursor);
  scrollBottom();

  try {
    const res = await fetch(`${API_BASE}/query/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, document_id: documentId }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let text = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      const lines = decoder.decode(value).split("\n");
      for (const line of lines) {
        if (line.startsWith("data: ")) {
          const token = line.slice(6);
          text += token;
          contentEl.textContent = text;
          contentEl.appendChild(cursor);
          scrollBottom();
        }
      }
    }

    cursor.remove();

  } catch {
    cursor.remove();
    contentEl.textContent = "Something went wrong. Check the backend.";
  }

  isStreaming = false;
  askBtn.disabled = false;
  questionEl.focus();
}
