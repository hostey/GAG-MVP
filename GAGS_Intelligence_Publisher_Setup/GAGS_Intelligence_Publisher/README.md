# GAGS Live Intelligence Publisher

This small Cloudflare Worker gives GAGS a persistent HTTPS JSON feed endpoint. It is separate from the Streamlit app.

- `GET /feed` requires `READ_TOKEN`. Put that same value in Streamlit's `gags_intelligence.feed_token`.
- `POST /publish` requires `WRITE_TOKEN`. A publisher that has the researched JSON can send it here.
- `GET /health` is a non-sensitive health check.
- The Worker stores the latest published feed in Cloudflare KV. GAGS displays at most six records.

## Important boundary

This service does not perform industry research and cannot read ChatGPT Dot messages by itself. It creates the URL and secure storage. A separate authorized publisher/bridge must POST the Dot research result to `/publish` every six hours. Until that bridge is connected, the feed can be updated manually with the PowerShell example below.

## Deploy from Windows PowerShell

### 1. Prerequisites

- A Cloudflare account with Workers enabled.
- Node.js installed so `node` and `npx` are available in PowerShell.
- This folder downloaded and extracted to a convenient location.

### 2. Generate two private tokens

From this folder, generate one token for GAGS to read the feed and one token for a publisher to write updates:

```powershell
$GagsReadToken = py -c "import secrets; print(secrets.token_urlsafe(32))"
$GagsWriteToken = py -c "import secrets; print(secrets.token_urlsafe(32))"
```

Keep both values private. The read token goes into the Worker and Streamlit secrets. The write token goes into the Worker and the scheduled publisher. Do not send either token in chat or commit them to Git.

### 3. Log in and deploy the Worker once

```powershell
npx wrangler login
npx wrangler deploy
```

Wrangler provisions the KV binding and prints the Worker URL. Save that URL; the feed endpoint will be the same address followed by `/feed`.

### 4. Configure Worker secrets

Add the read token:

```powershell
npx wrangler secret put READ_TOKEN
```

When Wrangler prompts, paste the value of `$GagsReadToken`. Add the writer token:

```powershell
npx wrangler secret put WRITE_TOKEN
```

Paste the value of `$GagsWriteToken` at the prompt. Cloudflare stores Worker secrets encrypted and exposes them to the Worker environment. Each `secret put` publishes a new Worker version.

### 5. Configure GAGS

Use the `workers.dev` address printed during the first deployment. If it is:

```text
https://gags-live-intelligence-publisher.YOUR-SUBDOMAIN.workers.dev
```

then configure GAGS with:

```toml
[gags_intelligence]
feed_url = "https://gags-live-intelligence-publisher.YOUR-SUBDOMAIN.workers.dev/feed"
feed_token = "PASTE_THE_READ_TOKEN_VALUE_HERE"
request_timeout_seconds = 8
```

Replace the example host with the exact address Wrangler prints. Add this section to the existing `.streamlit/secrets.toml` locally and to the app's **Settings → Secrets** in Streamlit Community Cloud. Keep your current `[auth]` and `[gags]` sections. Do not include `WRITE_TOKEN` in Streamlit secrets.

### 6. Publish an initial feed manually

Save a JSON object in `feed.json` using the contract in the GAGS feed guide. Each item needs a unique `id`, `title`, valid `updated_at`, and at least one labelled HTTPS source. Then publish it from PowerShell:

```powershell
$Headers = @{ Authorization = "Bearer $GagsWriteToken" }
$Body = Get-Content -Raw .\feed.json
Invoke-RestMethod -Method Post `
  -Uri "https://gags-live-intelligence-publisher.YOUR-SUBDOMAIN.workers.dev/publish" `
  -Headers $Headers `
  -ContentType "application/json" `
  -Body $Body
```

Replace the host with your deployed Worker address. This manual request demonstrates the publisher contract; it is not a six-hour automation.

## Automated six-hour publishing

To complete the intended Dot workflow, connect an authorized automation that receives the six-hour research output and POSTs the JSON payload to `/publish` with `Authorization: Bearer <WRITE_TOKEN>`. ChatGPT Dot's scheduled messages do not have a direct app webhook in this project, so do not assume that deploying this Worker automatically connects Dot. The feed response's `generated_at` records when the Worker accepted the latest publication.

## Security

- The read and write tokens are separate.
- `GET /feed` and `POST /publish` require bearer tokens.
- All source URLs must use HTTPS.
- The publisher rejects oversized payloads, duplicate IDs, missing timestamps, and items without source links.
- Feed items remain research leads, not verified evidence for GAGS cases.

