const FEED_KEY = "published-feed-v1";
const MAX_BODY_BYTES = 1_000_000;
const MAX_ITEMS = 100;

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store, max-age=0",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

function hasBearer(request, expected) {
  if (!expected) return false;
  const supplied = request.headers.get("Authorization") || "";
  const wanted = `Bearer ${expected}`;
  if (supplied.length !== wanted.length) return false;
  let difference = 0;
  for (let index = 0; index < wanted.length; index += 1) {
    difference |= supplied.charCodeAt(index) ^ wanted.charCodeAt(index);
  }
  return difference === 0;
}

function boundedText(value, limit) {
  return typeof value === "string" ? value.trim().slice(0, limit) : "";
}

function validDate(value) {
  return typeof value === "string" && value.length <= 64 && Number.isFinite(Date.parse(value));
}

function normaliseFeed(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("Body must be a JSON object.");
  }
  if (!Array.isArray(payload.items) || payload.items.length > MAX_ITEMS) {
    throw new Error(`items must be an array with no more than ${MAX_ITEMS} entries.`);
  }

  const seen = new Set();
  const items = payload.items.map((raw, index) => {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error(`items[${index}] must be an object.`);
    }
    const id = boundedText(raw.id, 120);
    const title = boundedText(raw.title, 240);
    const updatedAt = boundedText(raw.updated_at, 64);
    if (!id || !title || !validDate(updatedAt)) {
      throw new Error(`items[${index}] needs an id, title, and valid updated_at timestamp.`);
    }
    if (seen.has(id)) throw new Error(`Duplicate item id: ${id}`);
    seen.add(id);

    const sourceInput = Array.isArray(raw.sources) ? raw.sources : [];
    const sources = sourceInput.slice(0, 10).map((source) => {
      const label = boundedText(source?.label || source?.title, 240);
      let url;
      try {
        url = new URL(String(source?.url || ""));
      } catch {
        return null;
      }
      if (url.protocol !== "https:" || !label) return null;
      return { label, url: url.toString() };
    }).filter(Boolean);
    if (!sources.length) {
      throw new Error(`items[${index}] must include at least one labelled HTTPS source.`);
    }

    const publishedAt = validDate(raw.published_at) ? raw.published_at : updatedAt;
    return {
      id,
      title,
      sector: boundedText(raw.sector || "Cross-sector", 100),
      location: boundedText(raw.location || "Nigeria", 120),
      published_at: publishedAt,
      updated_at: updatedAt,
      summary: boundedText(raw.summary, 2200),
      why_it_matters: boundedText(raw.why_it_matters, 1800),
      gags_relevance: boundedText(raw.gags_relevance, 1800),
      centre_opportunity: boundedText(raw.centre_opportunity, 1800),
      confidence: boundedText(raw.confidence || "Not stated", 40),
      sources,
    };
  });

  items.sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at));
  return {
    publisher: boundedText(payload.publisher || "GAGS Live Intelligence Publisher", 120),
    generated_at: new Date().toISOString(),
    items,
  };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health" && request.method === "GET") {
      return json({ status: "ok", service: "GAGS Live Intelligence Publisher" });
    }

    if (url.pathname === "/feed" && request.method === "GET") {
      if (!hasBearer(request, env.READ_TOKEN)) return json({ error: "Unauthorized" }, 401);
      const stored = await env.FEED_STORE.get(FEED_KEY);
      return json(stored ? JSON.parse(stored) : {
        publisher: "GAGS Live Intelligence Publisher",
        generated_at: null,
        items: [],
      });
    }

    if (url.pathname === "/publish" && request.method === "POST") {
      if (!hasBearer(request, env.WRITE_TOKEN)) return json({ error: "Unauthorized" }, 401);
      const declaredLength = Number(request.headers.get("Content-Length") || "0");
      if (declaredLength > MAX_BODY_BYTES) return json({ error: "Request exceeds the 1 MB limit." }, 413);
      const body = await request.arrayBuffer();
      if (body.byteLength > MAX_BODY_BYTES) return json({ error: "Request exceeds the 1 MB limit." }, 413);
      let payload;
      try {
        payload = JSON.parse(new TextDecoder().decode(body));
      } catch {
        return json({ error: "Request body must be valid JSON." }, 400);
      }
      let feed;
      try {
        feed = normaliseFeed(payload);
      } catch (error) {
        return json({ error: error.message }, 400);
      }
      const replace = payload.mode === "replace";
      let existingItems = [];
      if (!replace) {
        const previous = await env.FEED_STORE.get(FEED_KEY);
        if (previous) {
          try {
            const parsed = JSON.parse(previous);
            if (Array.isArray(parsed.items)) existingItems = parsed.items;
          } catch {
            existingItems = [];
          }
        }
      }
      const merged = new Map();
      for (const item of existingItems) {
        if (item && typeof item.id === "string") merged.set(item.id, item);
      }
      for (const item of feed.items) merged.set(item.id, item);
      const items = Array.from(merged.values())
        .sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at))
        .slice(0, MAX_ITEMS);
      feed.items = items;
      feed.generated_at = new Date().toISOString();
      await env.FEED_STORE.put(FEED_KEY, JSON.stringify(feed));
      return json({
        status: "published",
        received_count: payload.items.length,
        stored_count: feed.items.length,
        generated_at: feed.generated_at,
      });
    }

    return json({ error: "Not found" }, 404);
  },
};
