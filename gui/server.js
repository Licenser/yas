// What the page asks of the server: its model and how far its load has come, the catalog, an answer as it is
// written, a text's HTML, its experts and what GLADOS and the stats tell.

// Where the browser keeps the API key between visits.
export const KEY = "yas-key";

// A request the server refused, with its status and the reason it gave.
export class Refused extends Error {
  constructor(status, reason) {
    super(reason);
    this.status = status;
  }
}

export class Server {
  // `key` gives the API key at each request, or nothing when the server asks for none.
  constructor(origin, key) {
    this.origin = origin;
    this.key = key;
  }

  // The response to a GET of `path`, or to a POST of `body` as JSON when there is one.
  async ask(path, body, signal) {
    const headers = {};
    const key = this.key();
    if (key) headers.authorization = `Bearer ${key}`;
    if (body !== undefined) headers["content-type"] = "application/json";
    const response = await fetch(new URL(path, this.origin), {
      method: body === undefined ? "GET" : "POST",
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!response.ok) throw new Refused(response.status, await reason(response));
    return response;
  }

  // The models by name: the loaded one, if any, with what it offers of its thinking, then the others
  // that are installed, each with its family and the LoRAs for that.
  async models() {
    return (await (await this.ask("/v1/models")).json()).data;
  }

  // Has the installed model `name` answer from now on, which the server loads first with `loras`, each an
  // id and a scale, or with those it was installed with where none are given.
  async switchTo(name, loras) {
    await this.ask("/api/model", { model: name, loras });
  }

  // How far the model's load has come: its step, and the share placed in memory and on the GPUs.
  async loading() {
    return (await this.ask("/api/loading")).json();
  }

  // The catalog by its families: how each of its offers stands, and what can be done with it.
  async catalog() {
    return (await this.ask("/api/catalog")).json();
  }

  // Has `action` done with what the catalog offers as `id`, and gives the catalog as it then is.
  async order(id, action) {
    return (await this.ask("/api/catalog", { id, action })).json();
  }

  // Where the engine's experts are and how hot, by `heat` when one is named.
  async experts(heat) {
    const by = heat ? `?heat=${encodeURIComponent(heat)}` : "";
    return (await this.ask(`/api/experts${by}`)).json();
  }

  // What the GLADOS page shows, as it changes: GLADOS's `scene` of its work, the `stats` of the answers, how far the
  // model's `load` has come, or why there is no model to tell of, `away`.
  async *live(signal) {
    const response = await this.ask("/api/glados", undefined, signal);
    for await (const data of events(response.body)) yield JSON.parse(data);
  }

  // The HTML of a markdown text.
  async html(text) {
    const translated = await (await this.ask("/api/markdown", { text })).json();
    return translated.html;
  }

  // The answer to a chat's `messages`, their pictures as `data:` URLs, as it is written: its reasoning
  // and texts, then how it ended and what it took. The model reasons with `effort`, as the server's menu names it, and for up to
  // `budget` tokens, or any number when that is 0.
  async *answer(messages, { effort, budget }, signal) {
    // The model's chat template decides what becomes of the reasoning of earlier answers.
    const sent = messages.map(({ role, content, pictures, thought }) =>
      ({ role, content: parts(content, pictures), reasoning_content: thought || undefined }));
    const body = { messages: sent, stream: true, stream_options: { include_usage: true } };
    if (effort) body.reasoning_effort = effort;
    if (budget) body.reasoning_budget_tokens = budget;
    const response = await this.ask("/v1/chat/completions", body, signal);
    for await (const data of events(response.body)) {
      if (data === "[DONE]") return;
      const chunk = JSON.parse(data);
      if (chunk.error) throw new Refused(response.status, chunk.error.message);
      const choice = chunk.choices?.[0];
      if (choice?.delta?.reasoning_content) yield { thought: choice.delta.reasoning_content };
      if (choice?.delta?.content) yield { text: choice.delta.content };
      if (choice?.finish_reason) yield { finish: choice.finish_reason };
      if (chunk.usage) yield { usage: chunk.usage, timings: chunk.timings };
    }
  }
}

// A message's `text` as the server reads it, after its `pictures` where it has some.
function parts(text, pictures) {
  if (!pictures?.length) return text;
  const shown = pictures.map((url) => ({ type: "image_url", image_url: { url } }));
  return text ? [...shown, { type: "text", text }] : shown;
}

// What the body of a refused request says went wrong.
async function reason(response) {
  const text = await response.text();
  try {
    return JSON.parse(text).error.message;
  } catch {
    return text || response.statusText;
  }
}

// The data of each server-sent event of `body`, in order.
async function* events(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    pending += decoder.decode(value, { stream: true });
    const whole = pending.split("\n\n");
    pending = whole.pop();
    for (const event of whole) {
      const data = event.split("\n").filter((line) => line.startsWith("data:"));
      if (data.length) yield data.map((line) => line.slice(5).trimStart()).join("\n");
    }
  }
}
