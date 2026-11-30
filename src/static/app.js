"use strict";

const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const form = document.getElementById("ask");
const question = document.getElementById("question");
const send = document.getElementById("send");
const newChat = document.getElementById("new-chat");
const dryRun = document.getElementById("dry-run");

// each tab is its own conversation; a new chat starts a new one.
let session = crypto.randomUUID();
// once the agent has answered, a follow up needs the app to still hold this conversation.
let continuing = false;
let busy = false;

function checkStatus() {
  fetch("/api/status")
    .then((response) => response.json())
    .then((status) => {
      dryRun.hidden = !status.dry_run;
    })
    .catch(() => {});
}

checkStatus();
// the app may have restarted in the other mode while this tab was in the background.
window.addEventListener("focus", checkStatus);

function scrollToEnd() {
  chat.scrollTop = chat.scrollHeight;
}

function refresh() {
  send.disabled = busy || question.value.trim() === "";
  // a taller question box leaves less room above it, so keep the latest message in view.
  const top = chat.scrollTop;
  const atEnd = chat.scrollHeight - top - chat.clientHeight < 4;
  question.style.height = "auto";
  question.style.height = question.scrollHeight + "px";
  if (atEnd) scrollToEnd();
  else chat.scrollTop = top;
}

function addMessage(kind, text) {
  const message = document.createElement("div");
  message.className = "message " + kind;
  message.textContent = text;
  chat.appendChild(message);
  scrollToEnd();
  return message;
}

function addAnswer(html, userMessage) {
  const message = addMessage("assistant", "");
  // the server renders the answer with raw html switched off, so this holds only its own tags.
  message.innerHTML = html;
  for (const link of message.querySelectorAll("a")) {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  // show the question with the start of its answer, or just the answer if the question is long.
  const start = userMessage.offsetHeight > chat.clientHeight / 3 ? message : userMessage;
  start.scrollIntoView({ block: "start" });
}

async function ask(text) {
  const asked = session;
  busy = true;
  empty.hidden = true;
  newChat.hidden = false;
  question.value = "";
  refresh();
  const userMessage = addMessage("user", text);
  const pending = addMessage("assistant pending", "Thinking…");
  let reply;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session: asked, question: text, continuing }),
    });
    const data = await response.json().catch(() => ({}));
    if (typeof data.dry_run === "boolean") dryRun.hidden = !data.dry_run;
    reply = response.ok && typeof data.html === "string" ? data : { error: data.error };
  } catch {
    reply = { error: "Lost contact with the app. Is it still running?" };
  }
  // a reply that arrives after a new chat has started belongs to the old one.
  if (asked !== session) return;
  pending.remove();
  if (reply.html !== undefined) {
    addAnswer(reply.html, userMessage);
    // a dry run holds no conversation, so there is nothing for a follow up to lose.
    if (!reply.dry_run) continuing = true;
  } else {
    addMessage("assistant error", reply.error || "Something went wrong. The details are in the terminal.");
    // offer the question again, unless something new was typed while waiting.
    if (!question.value) question.value = text;
  }
  busy = false;
  refresh();
  question.focus();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (text && !busy) ask(text);
});

question.addEventListener("input", refresh);
window.addEventListener("resize", refresh);

question.addEventListener("keydown", (event) => {
  // Safari ends an input method's composition with an Enter that isComposing misses, coded 229.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    form.requestSubmit();
  }
});

for (const suggestion of document.querySelectorAll(".suggestion")) {
  suggestion.addEventListener("click", () => {
    if (!busy) ask(suggestion.textContent);
  });
}

// a question still in the box stays there, ready to ask in the new chat.
newChat.addEventListener("click", () => {
  session = crypto.randomUUID();
  continuing = false;
  busy = false;
  for (const message of chat.querySelectorAll(".message")) message.remove();
  empty.hidden = false;
  newChat.hidden = true;
  refresh();
  question.focus();
});

question.focus();
