const box = document.getElementById("message");
const result = document.getElementById("result");
let timer, latest = 0;

function show(css, title, chance, reasons) {
  result.className = css;
  result.hidden = false;
  document.getElementById("label").textContent = title;
  document.getElementById("chance").textContent = chance;
  document.getElementById("reasons").textContent = reasons;
}

async function check() {
  const ticket = ++latest;
  if (!box.value.trim()) { result.hidden = true; return; }
  try {
    const reply = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: box.value }),
    });
    const data = await reply.json();
    if (ticket !== latest) return;  // a newer check has already started
    if (!reply.ok) return show("", "Could not check this message", data.error, "");
    if (data.label === "unknown") return show("", "Not enough text to tell", "Add a few more words.", "");
    const spam = data.label === "spam";
    show(spam ? "spam" : "ok", spam ? "Spam" : "Not spam",
      `Spam score: ${(data.spam_probability * 100).toFixed(1)}%`,
      data.reasons.length ? `Words that counted most: ${data.reasons.join(", ")}` : "");
  } catch {
    if (ticket === latest) show("", "Could not reach the server", "Check that app.py is running.", "");
  }
}

box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(check, 250); });
document.querySelectorAll("[data-text]").forEach((b) =>
  b.addEventListener("click", () => { box.value = b.dataset.text; check(); }));
