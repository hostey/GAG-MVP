const FEED_KEY = "published-feed-v1";
const SYNC_STATUS_KEY = "drive-sync-status-v1";
const MAX_BODY_BYTES = 1_000_000;
const MAX_ITEMS = 100;
const GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token";
const GOOGLE_DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.readonly";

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
    throw new Error("Drive source must contain a JSON object.");
  }
  if (!Array.isArray(payload.items) || payload.items.length > MAX_ITEMS) {
    throw new Error(`Drive source items must be an array with no more than ${MAX_ITEMS} entries.`);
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
      // Preserve the complete Centre opportunity narrative. The request body
      // is already capped at 1 MB, so this per-field bound remains ample while
      // avoiding silent truncation of longer research recommendations.
      centre_opportunity: boundedText(raw.centre_opportunity, 20000),
      // Keep the source brief so GAGS can render the complete proposed section
      // rather than only the short opportunity summary above.
      full_brief_markdown: boundedText(raw.full_brief_markdown, 50000),
      confidence: boundedText(raw.confidence || "Not stated", 80),
      sources,
    };
  });

  items.sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at));
  return {
    publisher: boundedText(payload.publisher || "GAGS Live Intelligence Publisher", 120),
    generated_at: new Date().toISOString(),
    source_generated_at: validDate(payload.generated_at) ? payload.generated_at : null,
    source_item_count: items.length,
    items,
  };
}

function base64Url(bytes) {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function pemToArrayBuffer(pem) {
  const encoded = String(pem || "")
    .replace("-----BEGIN PRIVATE KEY-----", "")
    .replace("-----END PRIVATE KEY-----", "")
    .replace(/\s+/g, "");
  if (!encoded) throw new Error("The Google service-account private key is missing.");
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes.buffer;
}

function serviceAccount(env) {
  if (!env.GOOGLE_SERVICE_ACCOUNT_JSON) {
    throw new Error("Google service-account credentials are not configured on the Worker.");
  }
  let credentials;
  try {
    credentials = JSON.parse(env.GOOGLE_SERVICE_ACCOUNT_JSON);
  } catch {
    throw new Error("Google service-account secret is not valid JSON.");
  }
  if (credentials?.type !== "service_account" || !credentials.client_email || !credentials.private_key) {
    throw new Error("Google service-account secret is missing required fields.");
  }
  return credentials;
}

async function googleAccessToken(credentials) {
  const now = Math.floor(Date.now() / 1000);
  const header = base64Url(new TextEncoder().encode(JSON.stringify({ alg: "RS256", typ: "JWT" })));
  const claim = base64Url(new TextEncoder().encode(JSON.stringify({
    iss: credentials.client_email,
    scope: GOOGLE_DRIVE_SCOPE,
    aud: GOOGLE_TOKEN_URL,
    iat: now,
    exp: now + 3600,
  })));
  const signingInput = `${header}.${claim}`;
  const key = await crypto.subtle.importKey(
    "pkcs8",
    pemToArrayBuffer(credentials.private_key),
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign(
    "RSASSA-PKCS1-v1_5",
    key,
    new TextEncoder().encode(signingInput),
  );
  const assertion = `${signingInput}.${base64Url(new Uint8Array(signature))}`;
  const response = await fetch(GOOGLE_TOKEN_URL, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
      assertion,
    }),
  });
  if (!response.ok) throw new Error(`Google token request failed (HTTP ${response.status}).`);
  const payload = await response.json();
  if (!payload.access_token) throw new Error("Google did not return an access token.");
  return payload.access_token;
}

async function readDriveJson(env) {
  const fileId = boundedText(env.DRIVE_FILE_ID, 200);
  if (!fileId) throw new Error("DRIVE_FILE_ID is not configured.");
  const accessToken = await googleAccessToken(serviceAccount(env));
  const response = await fetch(
    `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}?alt=media`,
    { headers: { Authorization: `Bearer ${accessToken}`, Accept: "application/json" } },
  );
  if (!response.ok) throw new Error(`Google Drive file read failed (HTTP ${response.status}).`);
  const declaredLength = Number(response.headers.get("Content-Length") || "0");
  if (declaredLength > MAX_BODY_BYTES) throw new Error("Drive JSON exceeds the 1 MB limit.");
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength > MAX_BODY_BYTES) throw new Error("Drive JSON exceeds the 1 MB limit.");
  try {
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    throw new Error("The Drive file is not valid JSON.");
  }
}

async function syncFromDrive(env) {
  const startedAt = new Date().toISOString();
  try {
    const payload = await readDriveJson(env);
    const feed = normaliseFeed(payload);
    if (feed.items.length === 0) throw new Error("Drive source contains no active items; previous feed was kept.");
    await env.FEED_STORE.put(FEED_KEY, JSON.stringify(feed));
    const status = {
      status: "ok",
      checked_at: new Date().toISOString(),
      source_generated_at: feed.source_generated_at,
      source_item_count: feed.source_item_count,
    };
    await env.FEED_STORE.put(SYNC_STATUS_KEY, JSON.stringify(status));
    return status;
  } catch (error) {
    const status = {
      status: "error",
      checked_at: new Date().toISOString(),
      started_at: startedAt,
      error: boundedText(error?.message || "Drive sync failed.", 240),
    };
    await env.FEED_STORE.put(SYNC_STATUS_KEY, JSON.stringify(status));
    return status;
  }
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
        source_generated_at: null,
        items: [],
      });
    }

    if (url.pathname === "/status" && request.method === "GET") {
      if (!hasBearer(request, env.READ_TOKEN)) return json({ error: "Unauthorized" }, 401);
      const status = await env.FEED_STORE.get(SYNC_STATUS_KEY);
      return json(status ? JSON.parse(status) : { status: "not_run" });
    }

    if (url.pathname === "/sync-drive" && request.method === "POST") {
      if (!hasBearer(request, env.WRITE_TOKEN)) return json({ error: "Unauthorized" }, 401);
      const status = await syncFromDrive(env);
      return json(status, status.status === "ok" ? 200 : 502);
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
      feed.items = Array.from(merged.values())
        .sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at))
        .slice(0, MAX_ITEMS);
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

  async scheduled(_controller, env, context) {
    context.waitUntil(syncFromDrive(env));
  },
};
