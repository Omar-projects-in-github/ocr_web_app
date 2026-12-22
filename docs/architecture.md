# Architecture

This document covers how the system behaves at runtime: startup, concurrency, state, limits and trust boundaries. For the overview, animations and sequence diagrams, see the [README](../README.md). For the reasoning behind the design, see [decisions.md](decisions.md).

![System architecture](diagrams/system-architecture.png)

## Services

All services are defined in [`docker-compose.yml`](../docker-compose.yml) and share one Docker network.

| Service | Image or base | Listens on | Starts after |
|---|---|---|---|
| `vllm` | `vllm/vllm-openai:latest` | 8000, published on `127.0.0.1:8000` | – |
| `backend` | `nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04` | 8002, internal | `vllm` is healthy |
| `frontend` | `python:3.13-slim` | 8501, internal | `backend` has started |
| `nginx` | `nginx:1.27-alpine` | 80, published on `8080` | `frontend` has started |
| `ngrok` | `ngrok/ngrok:latest` | 4040, published on `127.0.0.1:4041` | `nginx` has started |

Every service uses `restart: unless-stopped`. Only `vllm` reserves a GPU (device 0).

## Startup

1. vLLM loads the OCR model weights from a read-only host folder. Docker checks `GET /v1/models` every 10 seconds, with a 60-second start period and 30 retries.
2. When vLLM is healthy, the backend starts. The API accepts requests immediately.
3. A background thread sends one generated image to the model. If it succeeds, `GET /health` reports `"model_ready": true`. If it fails, the error is logged and the API keeps running.

No service currently calls `/health`. It is there for manual checks and monitoring.

## Concurrency

Several users can submit documents at the same time. The work narrows at each stage:

| Stage | Parallelism |
|---|---|
| Streamlit | One script run per browser session. It stays in the polling loop until the job ends. |
| FastAPI | One process. Status requests only read a dictionary, so they stay fast during OCR. |
| Worker threads | One per upload, with no upper limit |
| Pages in one PDF | One at a time, in order |
| vLLM | One sequence at a time (`--max-num-seqs 1`). Other requests wait inside vLLM. |

vLLM is therefore the bottleneck. Two PDFs submitted together take turns on the GPU, page by page.

## State

The application has no database. State exists in four places:

| State | Location | Lifetime |
|---|---|---|
| Uploaded file | Streamlit memory | While the file stays selected in the session |
| Uploaded file | Temporary file in the backend container | Until the job ends |
| Job status and text | `jobs` dictionary in the backend process | Until the backend restarts |
| Displayed result | Streamlit session state | Until the page is refreshed or closed |

A lock protects job updates from worker threads and reads from the status endpoint.

If the backend stops during a job, the job is lost. Its temporary file may stay in the container, because the cleanup step does not run.

## Limits and timeouts

| Limit | Value | Set in |
|---|---|---|
| Upload size | 20 MB | Streamlit, Nginx and FastAPI |
| Request rate | 10 requests/s, burst of 40 | `nginx/nginx.conf` |
| PDF length | 30 pages | `backend/app/services/pdf.py` |
| Rendered page size | About 16 million pixels | `backend/app/services/pdf.py` |
| Model output | 12,384 tokens per page | `MAX_OUTPUT_TOKENS` |
| Model retries | 6 | OCR client default |
| Submit request | 60 s | `frontend/app.py` |
| Status request | 30 s | `frontend/app.py` |
| Nginx read and send timeout | 1200 s | `nginx/nginx.conf` |
| GPU memory used by vLLM | 30% | `docker-compose.yml` |

There is no overall time limit on a job. Streamlit polls until the job is completed or failed, or until a status request goes wrong.

## Configuration

| Variable | Service | Purpose |
|---|---|---|
| `NGROK_AUTHTOKEN`, `NGROK_DOMAIN` | `ngrok` | Tunnel credentials and public address, read from `.env` |
| `OCR_API_URL` | `frontend` | Address of the OCR API |
| `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` | `frontend` | Upload limit in MB |
| `VLLM_API_BASE`, `VLLM_MODEL_NAME`, `VLLM_API_KEY` | `backend` | Connection to the model server |
| `MAX_OUTPUT_TOKENS` | `backend` | Maximum output length per page |

The model folder is an absolute host path in `docker-compose.yml`. Change it when deploying on another server.

## Trust boundaries

- **Public:** the ngrok address. There is no login, so anyone with the link can submit documents.
- **Host network:** Nginx on port 8080. Requests here skip ngrok and, without an `X-Forwarded-For` header, also skip the rate limit.
- **Host only:** vLLM on port 8000 and the ngrok inspector on port 4041. vLLM runs without an API key check, and `VLLM_API_KEY` is a placeholder.
- **Internal:** Streamlit and FastAPI, reachable only from the Docker network.

OCR runs on the project's own GPU, and documents are not sent to an external OCR provider. Uploads and results do pass through ngrok when the public address is used.

## Scaling path

These are the steps that would remove today's limits. None of them is implemented.

1. **Raise `--max-num-seqs`** to let vLLM batch requests, then measure latency and GPU memory.
2. **Remove finished jobs after a set time** so memory does not keep growing.
3. **Move job state to a shared store** such as Redis. Jobs would survive restarts, and more than one backend process could run.
4. **Add a queue with a fixed number of workers** in place of one thread per upload, so load is bounded.