const API_BASE = "";

const questionInput = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const sourceFilter = document.getElementById("source-filter");
const optTransform = document.getElementById("opt-transform");
const optHybrid = document.getElementById("opt-hybrid");
const optRerank = document.getElementById("opt-rerank");
const statusEl = document.getElementById("status");
const answerEl = document.getElementById("answer");
const traceEl = document.getElementById("trace");
const resultsEl = document.getElementById("results");
const infoEl = document.getElementById("pipeline-info");

function setStatus(text, isError = false) {
  statusEl.hidden = !text;
  statusEl.textContent = text;
  statusEl.className = "status" + (isError ? " status--error" : "");
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fmt(value) {
  return value === null || value === undefined ? "–" : value.toFixed(3);
}

async function loadSources() {
  try {
    const res = await fetch(`${API_BASE}/sources`);
    if (!res.ok) return;
    const sources = await res.json();
    for (const name of Object.keys(sources).sort()) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      sourceFilter.appendChild(option);
    }
  } catch (err) {
    console.warn("Не удалось загрузить список документов:", err);
  }
}

async function loadInfo() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const info = await res.json();
    if (info.status !== "ok") return;
    infoEl.textContent =
      `Эмбеддинги: ${info.embedder} · реранкер: ${info.reranker} · чанков в индексе: ${info.chunks}`;
  } catch (err) {
    console.warn(err);
  }
}

function renderAnswer(data) {
  answerEl.hidden = false;
  answerEl.innerHTML = "";
  answerEl.appendChild(el("div", "answer__text", data.answer));
  answerEl.appendChild(el("div", "answer__model", `Модель: ${data.model}`));
  if (data.warning) answerEl.appendChild(el("div", "answer__warning", data.warning));
}

function renderTrace(query, trace, contextInfo) {
  traceEl.hidden = false;
  traceEl.innerHTML = "";
  const details = el("details");
  details.appendChild(el("summary", null, "Как найден ответ"));

  const rows = [
    ["Запросы после трансформации", query.variants.join("  |  ")],
    ["Номера заданий в вопросе", query.task_numbers.length ? query.task_numbers.join(", ") : "–"],
    ["Подсказки по источнику", query.source_hints.length ? query.source_hints.join(", ") : "–"],
    ["Кандидатов после слияния", `${trace.fused_candidates} (dense: ${trace.dense_hits}, BM25: ${trace.bm25_hits})`],
    ["Реранкер", trace.reranker],
    ["Время, мс", `трансформация ${trace.transform_ms} · поиск ${trace.search_ms} · реранкинг ${trace.rerank_ms}`],
  ];
  if (contextInfo) {
    rows.push(["Контекст", `${contextInfo.chars} символов${contextInfo.truncated ? " (обрезан)" : ""}, дублей отброшено: ${trace.dropped_duplicates}`]);
  }
  for (const [label, value] of rows) {
    const row = el("div", "trace__row");
    row.appendChild(el("span", "trace__label", label));
    row.appendChild(el("span", "trace__value", String(value)));
    details.appendChild(row);
  }
  traceEl.appendChild(details);
}

function renderCards(items) {
  resultsEl.innerHTML = "";
  for (const item of items) {
    const card = el("article", "result-card");
    const meta = el("div", "result-card__meta");
    const where = item.title && item.title !== item.source ? `${item.source} · ${item.title}` : item.source;
    meta.appendChild(el("span", null, (item.index ? `[${item.index}] ` : "") + where));
    meta.appendChild(el("span", "result-card__score", fmt(item.score)));
    card.appendChild(meta);
    card.appendChild(el("div", "result-card__text", item.text));
    if (item.details) card.appendChild(el("div", "result-card__parent", item.details));
    resultsEl.appendChild(card);
  }
}

function currentOptions() {
  return {
    filters: sourceFilter.value ? { source: sourceFilter.value } : null,
    use_transform: optTransform.checked,
    use_hybrid: optHybrid.checked,
    use_rerank: optRerank.checked,
  };
}

async function post(path, body) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function ask() {
  const question = questionInput.value.trim();
  if (!question) return;

  answerEl.hidden = true;
  traceEl.hidden = true;
  resultsEl.innerHTML = "";
  askButton.disabled = true;
  setStatus("Ищу ответ...");

  try {
    const data = await post("/ask", { question, ...currentOptions() });
    setStatus("");
    renderAnswer(data);
    renderTrace(data.query, data.trace, { chars: data.context_chars, truncated: data.context_truncated });
    renderCards(data.context.map((f) => ({
      index: f.index,
      source: f.source,
      title: f.title,
      text: f.text,
      score: f.score,
      details: [
        f.expanded ? "Развёрнут до родительского блока." : "",
        f.also_in.length ? `Такой же фрагмент есть в: ${f.also_in.join(", ")}` : "",
      ].filter(Boolean).join(" "),
    })));
  } catch (err) {
    setStatus("Ошибка: " + err.message, true);
  } finally {
    askButton.disabled = false;
  }
}

askButton.addEventListener("click", ask);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ask();
  }
});

loadSources();
loadInfo();
