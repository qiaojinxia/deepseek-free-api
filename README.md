# DeepSeek Free API

> Turn DeepSeek's **free web chat** into an **OpenAI-compatible API** you can self-host.

Any app that works with the OpenAI API (ChatGPT clients, LangChain, Cursor, etc.) can now use DeepSeek — for free, locally, with one command.

## Features

- **OpenAI-compatible** — drop-in replacement for `/v1/chat/completions` and `/v1/models`
- **Any model name accepted** — send `gpt-4o`, `claude-3.5-sonnet`, whatever you like; it all routes to DeepSeek
- **Streaming & non-streaming** — full SSE support, just like OpenAI
- **Auto POW solving** — proof-of-work challenges solved automatically via WASM (~0.1 s)
- **DeepSeek R1 thinking mode** — use model name `deepseek-reasoner` (or anything containing `think` / `r1`)
- **Web search mode** — use model name `deepseek-search` (or anything containing `search`)
- **Session reuse** — optionally pin a browser session to avoid creating new ones

## Prerequisites

- **Python 3.9+**
- **Node.js** (any recent version — used for WASM POW solver)

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/qiaojinxia/deepseek-free-api.git
cd deepseek-free-api
pip install -r requirements.txt
```

### 2. Get your DeepSeek credentials

You need 3 things from your browser: **Bearer Token**, **Cookies**, and (optionally) **Session ID**.

<details>
<summary><b>Step-by-step guide (click to expand)</b></summary>

#### Step 1: Open DeepSeek and log in

Go to [chat.deepseek.com](https://chat.deepseek.com) and log in to your account.

#### Step 2: Open browser DevTools

- **Chrome / Edge**: Press `F12` or `Ctrl+Shift+I` (Mac: `Cmd+Option+I`)
- **Safari**: Enable via Preferences → Advanced → "Show Develop menu", then `Cmd+Option+I`
- **Firefox**: Press `F12`

Switch to the **Network** tab.

#### Step 3: Send a message

Type anything in the DeepSeek chat and send it. You'll see network requests appear in DevTools.

#### Step 4: Find the `completion` request

Look for a request named `completion` (the URL ends with `/api/v0/chat/completion`). Click on it.

#### Step 5: Copy Bearer Token

In the **Headers** tab of that request, find:

```
Authorization: Bearer xxxxxxxxxxxxxxxxxxxx
```

Copy everything **after** `Bearer ` — that's your `bearer_token`.

#### Step 6: Copy Cookies

In the same **Headers** tab, find the `Cookie` header. It looks like:

```
ds_session_id=abc123; HWWAFSESID=def456; HWWAFSESTIME=789...
```

Copy each `key=value` pair into the `cookies` section of `config.yaml`:

```yaml
cookies:
  ds_session_id: "abc123"
  HWWAFSESID: "def456"
  HWWAFSESTIME: "789"
  # ... add all cookie pairs
```

#### Step 7: Copy Session ID (optional)

Look at the browser address bar. The URL looks like:

```
https://chat.deepseek.com/a/chat/s/b6c93d4b-ddef-48dd-a01f-5aa687f1e235
```

The last part (`b6c93d4b-ddef-48dd-a01f-5aa687f1e235`) is the Session ID. Copy it to `session_id` in config. This is optional — if not set, the proxy will auto-create new sessions.

</details>

#### Quick method: Copy from curl

An even faster way — right-click the `completion` request in DevTools → **Copy as cURL**. Then paste it and extract:

| Field | Where to find in curl | Config key |
|---|---|---|
| Bearer Token | `-H 'authorization: Bearer xxx'` | `bearer_token` |
| Cookies | `-b 'ds_session_id=xxx; ...'` or `-H 'cookie: ...'` | `cookies` |
| Session ID | `"chat_session_id":"xxx"` in `--data-raw` | `session_id` |

### 3. Create config

```bash
cp config.yaml.example config.yaml
# Edit config.yaml with your credentials from above
```

### 4. Start

```bash
python main.py
```

The proxy is now running at **http://localhost:8787**.

## Usage

### curl

```bash
curl http://localhost:8787/v1/chat/completions \
  -H "Authorization: Bearer sk-your-custom-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-your-custom-api-key",
    base_url="http://localhost:8787/v1",
)

# Streaming
for chunk in client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Node.js

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  apiKey: "sk-your-custom-api-key",
  baseURL: "http://localhost:8787/v1",
});

const completion = await client.chat.completions.create({
  model: "gpt-4o",
  messages: [{ role: "user", content: "Hello!" }],
});
console.log(completion.choices[0].message.content);
```

## Model Routing

You can send **any** model name. The proxy maps it by keywords:

| Keyword in model name | Behavior |
|---|---|
| `reasoner`, `think`, `r1` | Deep thinking mode (DeepSeek R1) |
| `search` | Web search enabled |
| Anything else (`gpt-4o`, `claude-3.5-sonnet`, …) | Standard DeepSeek chat |

Named aliases also work: `deepseek-chat`, `deepseek-reasoner`, `deepseek-search`.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/v1/chat/completions` | Chat completions (OpenAI-compatible) |
| GET | `/v1/models` | List available models |
| GET | `/health` | Health check |

## Configuration

### config.yaml

See [`config.yaml.example`](config.yaml.example) for all options.

### Environment Variables

Override any config value via environment variables:

| Variable | Description |
|---|---|
| `DS_BEARER_TOKEN` | DeepSeek bearer token |
| `DS_SESSION_ID` | DeepSeek session ID |
| `PROXY_API_KEY` | API key for this proxy |
| `PROXY_PORT` | Listen port (default: 8787) |

```bash
DS_BEARER_TOKEN="your_token" python main.py
```

## Project Structure

```
deepseek-free-api/
├── main.py               # FastAPI app with OpenAI-compatible endpoints
├── deepseek_client.py    # DeepSeek web API client & SSE parser
├── pow_worker.js         # Node.js WASM POW solver
├── wasm/
│   └── sha3_wasm_bg.wasm # DeepSeek POW WASM module
├── config.py             # Config loader
├── config.yaml.example   # Example configuration
├── requirements.txt      # Python dependencies
└── README.md
```

## How It Works

```
Client (OpenAI format)
  │
  ▼
┌─────────────────────┐
│  FastAPI Proxy       │  localhost:8787
│  /v1/chat/completions│
└────────┬────────────┘
         │  1. Fetch POW challenge
         │  2. Solve via Node.js WASM (~0.1s)
         │  3. Forward request
         ▼
┌─────────────────────┐
│  chat.deepseek.com  │
│  /api/v0/chat/...   │
└────────┬────────────┘
         │  JSON-patch SSE stream
         ▼
┌─────────────────────┐
│  Response Converter  │  Converts DeepSeek's
│  JSON-patch → OpenAI │  custom SSE format to
└────────┬────────────┘  standard OpenAI SSE
         │
         ▼
Client receives OpenAI-format SSE
```

## Important Notes

- **Credentials expire** — DeepSeek web tokens and cookies expire periodically. When requests start failing, grab fresh ones from your browser.
- **Secure your proxy** — set a strong `api_key` in config if exposing to a network.

## Disclaimer

> **This project is provided for educational and personal use only.**
>
> - This is an **unofficial** project and is **not affiliated** with DeepSeek in any way.
> - Using this project may **violate DeepSeek's Terms of Service**. You are solely responsible for any consequences of your use.
> - The authors and contributors are **not responsible** for any misuse, damage, legal issues, or account bans resulting from the use of this project.
> - This project does **not** store, collect, or transmit any user data to third parties.
> - **No warranty** is provided, express or implied. Use at your own risk.
> - If DeepSeek officially objects to this project, it will be taken down immediately.
>
> By using this project, you agree that you understand and accept all risks involved.

## License

MIT
