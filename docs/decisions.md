# Design decisions

This file records the main choices behind the agent: what I decided, what I considered instead, the evidence, and what is still uncertain.

## The chat page

**Decision.** Alongside the terminal chat, the agent has a chat page in the browser, started with `make app`.
- A small web server, built with [Starlette](https://starlette.dev/) and run by Uvicorn, serves one page. The page has its own CSS and JavaScript and loads nothing from anywhere else.
- The server listens only on this computer, at `127.0.0.1`, and answers only requests addressed to `127.0.0.1` or `localhost`.
- Each browser tab keeps its own conversation, so a follow-up question carries the earlier ones, as in the terminal chat. The server keeps the 20 most recent conversations in memory.
- The agent writes its answers in Markdown, a plain-text format for bold, lists and tables. The server turns them into HTML with `markdown-it-py`, with raw HTML and images switched off.
- A dry run, the default, sends nothing to the model and so costs nothing. In a dry run the header says so, and every question gets a short reply that says how to get real answers.

**Why.**

- **Answers are easier to read on a page.** They often hold tables and lists, which are hard to follow in a terminal.
- **No one else should be able to spend on the OpenAI API key.** The server listens on `127.0.0.1` only, so other computers on the network can't reach it. A website open in the same browser can still send requests to it, and two things stop that:
  - The server refuses requests addressed to any other name. This blocks DNS rebinding, a trick where a website points its own name at this computer to get round the browser's rules.
  - It accepts questions only as JSON. Before a page on another site can send JSON, the browser asks the server for permission ([MDN on CORS](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS)), and this server never gives it.
- **Text from a study report must not be able to change the page.** The agent reads passages from study reports, and a passage could hold text written to steer it, known as prompt injection, which could end up in an answer.
  - Raw HTML in an answer shows as plain text, and an image shows as a link rather than being fetched.
  - A content security policy, a header that tells the browser what the page may load, lets the page load only its own files.
  - Another header stops the browser looking up the address of a link before it is clicked, which would tell the site behind the link that the answer had been shown.
  - So an answer can't run code on the page, and the browser contacts no other site unless you click a link in the answer.
- **It adds one package.** Starlette is the only new one. Uvicorn and `markdown-it-py` were already installed because Chroma, the database that holds the study report passages, needs them, and they are now pinned.

**Alternatives.**

- **Streamlit or Gradio**, Python libraries that build a chat page in a few lines. Both bring many packages and their own layout and styling, which is more than this page needs. Both also send usage statistics to their makers unless that is switched off ([Streamlit's settings](https://docs.streamlit.io/develop/api-reference/configuration/config.toml), [Gradio's settings](https://github.com/gradio-app/gradio/blob/main/guides/04_additional-features/10_environment-variables.md)).
- **FastAPI**, which is built on Starlette. It adds request checking and documentation pages, which a few small routes don't need.
- **A desktop window with Tkinter**, Python's built-in toolkit for windows. It needs no new package, but it can't show tables or formatted answers without a lot of extra code.
- **The terminal chat only.** It stays, and the page uses the same `Conversation` class.

**Evidence.**

- Offline tests, with the model mocked, check that:
  - each tab keeps its own conversation, through the real agent;
  - a conversation carries on after one of the agent's tools fails;
  - a follow-up in a conversation the app no longer holds gets a message saying the chat has ended;
  - malformed requests, and requests addressed to another name, are refused before any conversation starts, and the browser is never told that another site may send questions;
  - raw HTML, images and `javascript:` links in an answer don't survive, while a table keeps its column alignment;
  - the page sends its security headers;
  - a failed answer shows a short reason on the page, with the details in the terminal;
  - the page won't start with `DRY_RUN=false` and no key, listens on `127.0.0.1` only, and stops on Ctrl+C without printing an error.
- I used it in Google Chrome 158, driven by Playwright, at laptop and phone widths and in the dark colour scheme. I ran it in dry run, and with a stand-in for the agent that makes no API call. These all worked:
  - the suggested questions, and typed questions sent with Enter;
  - Shift+Enter for a new line, with the box growing to fit;
  - a long answer opening at its start, below its question, with the table's columns aligned;
  - New chat;
  - the messages for a refused question, for a stopped server and for a chat that ended when the app restarted, which put the question back in the box to send again.

**Trade-offs.**

- Conversations live in memory, as with the terminal chat. Reloading the page starts a new one, and after the app restarts, a follow-up question asks you to start a new chat.
- The page shows "Thinking…" until the whole answer is ready, rather than showing it word by word as the model writes.
- Starting a new chat while an answer is on its way drops that answer from the page, but the agent still finishes it, and with `DRY_RUN=false` it is still paid for.
