# OCR Web Application

## Goal

A web application where a user uploads an image or PDF document.
The server sends the document to an OCR model and returns the
transcribed text to the user.

<!-- **Live demo:** https://flame-tigress-unmovable.ngrok-free.dev -->

Upload a JPG/PNG/PDF (≤ 20 MB) and get the text back. It runs a vision-language OCR model on my own GPU server. (If you see an ngrok notice, click "Visit Site".)

### First version

Input:
 - JPG
 - JPEG
 - PNG
 - PDF

Output:
 - Plain text

First version does NOT include:
 - authentication
 - user accounts
 - database
 - payment
 - history
 - cloud storage
 - multiple users
 - job queues

## Contents

- [System architecture](#system-architecture)
- [How a request travels](#how-a-request-travels)
- [Components](#components)
- [Document processing lifecycle](#document-processing-lifecycle)
- [Sequence diagrams](#sequence-diagrams)
- [Job API](#job-api)
- [Error handling](#error-handling)
- [Technologies and protocols](#technologies-and-protocols)
- [Current limits](#current-limits)
- [Diagram sources](#diagram-sources)

## System architecture

The application runs as five Docker Compose services on one GPU server. ngrok gives it a public HTTPS address, so the server needs no open inbound port.

![System architecture: the browser connects through ngrok and Nginx to Streamlit, which calls FastAPI, which calls vLLM running the OCR model on a GPU](docs/diagrams/system-architecture.png)

Three design choices explain most of the behaviour:

- **The OCR API is private.** Nginx only forwards to Streamlit. Streamlit calls FastAPI from the server side, inside the Docker network.
- **OCR runs in the background.** FastAPI returns a job ID immediately, and Streamlit polls for progress. Long documents therefore do not hold an HTTP request open.
- **The model runs in its own service.** The backend reaches vLLM over HTTP, so the API code and the GPU process are separate containers.

## How a request travels

### 1. Upload and job submission

![Animation: a file travels from the browser to Streamlit, then to FastAPI, which creates a job and returns 202 Accepted](docs/diagrams/01-upload-and-job-submission.gif)

### 2. Background OCR and polling

![Animation: the worker thread sends pages to vLLM while Streamlit polls FastAPI every second until the text is ready](docs/diagrams/02-processing-and-polling.gif)

### 3. Failures

![Animation: four failure cases, from rate limiting in Nginx to an unreachable backend](docs/diagrams/03-error-handling.gif)

To pause or step through the animations, use the [video version](docs/diagrams/ocr-walkthrough.mp4).

## Components

![Component architecture: the parts inside the frontend, backend and inference containers and how they call each other](docs/diagrams/component-architecture.png)

| Layer | Component | Responsibility |
|---|---|---|
| External | ngrok cloud | Public HTTPS address, sends traffic through a tunnel to the ngrok agent |
| Infrastructure | ngrok agent | Opens the tunnel from inside the server and forwards to `nginx:80` |
| Infrastructure | Nginx ([`nginx.conf`](nginx/nginx.conf)) | Reverse proxy for Streamlit, WebSocket support, 20 MB body limit, rate limit of 10 requests/s with a burst of 40 |
| Frontend | Streamlit ([`app.py`](frontend/app.py)) | Upload form, job submission, polling, progress bar, result and TXT download |
| Backend | FastAPI ([`main.py`](backend/app/main.py)) | Validates uploads, creates jobs, starts worker threads, reports status and health |
| Backend | PDF service ([`pdf.py`](backend/app/services/pdf.py)) | Renders each PDF page to PNG with PyMuPDF, up to 30 pages |
| Backend | OCR service ([`ocr.py`](backend/app/services/ocr.py)) | Sends images to the model through an OCR client library and converts the output to Markdown |
| ML inference | vLLM | Serves the vision-language OCR model on GPU 0 behind an OpenAI-compatible API, one sequence at a time |

The benchmarking and evaluation code (`bench.py`, `benchmark_inference.py`, `benchmarking/`, `evaluation/`) runs offline. It is not part of the request path.

## Document processing lifecycle

1. **Upload.** The browser sends the file to Streamlit, which keeps it in memory.
2. **Submit.** When the user clicks **OCR**, Streamlit sends the file to `POST /ocr`.
3. **Validate.** FastAPI checks the extension, that the file is not empty, and that it is 20 MB or less.
4. **Create the job.** It saves the file to a temporary path, registers a job in memory, starts a thread and returns `202 Accepted` with a `job_id`.
5. **Prepare the images.** Images are converted to RGB. PDF pages are rendered to PNG at 1.5× scale, and very large pages are reduced to about 16 million pixels.
6. **Run OCR.** The OCR client resizes each image, encodes it as base64 PNG and sends it to vLLM with a layout prompt. Pages are processed one at a time, in order.
7. **Convert the output.** The model returns HTML with layout information. The backend converts it to Markdown and joins the pages with a blank line.
8. **Finish.** The job becomes `completed` or `failed`, and the temporary file is deleted in both cases.
9. **Return the result.** The next poll picks up the text. Streamlit shows it and offers it as a TXT file, so the "plain text" output may contain Markdown formatting such as `#` headings.

## Sequence diagrams

### Upload and job submission

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant B as Browser
    participant N as ngrok + Nginx
    participant S as Streamlit
    participant F as FastAPI
    participant W as Worker thread

    U->>B: Choose a file
    B->>N: PUT /_stcore/upload_file (HTTPS)
    N->>S: Forward if 20 MB or less
    S-->>B: 204 No Content
    U->>B: Click OCR
    B->>S: Button event (WebSocket, through ngrok + Nginx)
    S->>F: POST /ocr (multipart/form-data)
    F->>F: Check extension, content and size
    F->>F: Save temporary file, register job
    F->>W: Start background thread
    F-->>S: 202 Accepted, job_id
    Note over S,F: Streamlit starts polling while the worker runs
```

### Background OCR and polling

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as Streamlit
    participant F as FastAPI
    participant J as Job registry
    participant W as Worker thread
    participant V as vLLM + OCR model

    par Background OCR
        loop Each page, in order
            W->>J: current_page, total_pages
            W->>W: Render PDF page to PNG
            W->>V: POST /v1/chat/completions (base64 PNG + prompt)
            V-->>W: 200 OK, HTML with layout
            W->>W: Convert HTML to Markdown
        end
        W->>J: status = completed, text
        W->>W: Delete temporary file
    and Polling
        loop Every second while status is processing
            S->>F: GET /ocr/status/{job_id}
            F->>J: Read job
            J-->>F: Copy of job
            F-->>S: 200 OK, status and progress
            S-->>B: Update progress bar (WebSocket)
        end
    end
    S->>F: GET /ocr/status/{job_id}
    F-->>S: 200 OK, status = completed, text
    S-->>B: Show text and TXT download (WebSocket)
```

### Errors

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as Streamlit
    participant F as FastAPI
    participant W as Worker thread
    participant V as vLLM

    alt Invalid upload
        S->>F: POST /ocr
        F-->>S: 400 or 413 with detail
        S-->>B: Show the detail message
    else Processing fails after the job was accepted
        S->>F: POST /ocr
        F->>W: Start background thread
        F-->>S: 202 Accepted, job_id
        W->>V: POST /v1/chat/completions
        V-->>W: Error
        loop Up to 6 retries, waiting 2 s to 12 s
            W->>V: Retry with a higher temperature
            V-->>W: Error
        end
        W->>W: Mark job as failed, delete temporary file
        S->>F: GET /ocr/status/{job_id}
        F-->>S: 200 OK, status = failed, error
        S-->>B: Show the error message
    else Backend unreachable or request timeout
        S-xF: POST /ocr or GET /ocr/status/{job_id}
        S-->>B: Could not connect the OCR backend
    end
```

<details>
<summary><b>Startup and model warm-up</b></summary>

The backend waits until vLLM is healthy. It then sends one generated image to the model, so the first user does not pay for the cold start.

```mermaid
sequenceDiagram
    autonumber
    participant D as Docker Compose
    participant V as vLLM
    participant F as FastAPI
    participant T as Warm-up thread

    D->>V: Start container, load OCR model weights
    loop Every 10 s until healthy
        D->>V: GET /v1/models
    end
    V-->>D: 200 OK, service is healthy
    D->>F: Start backend, then frontend, Nginx and ngrok
    F->>T: Start warm-up in the background
    Note over F: API already accepts requests
    T->>V: POST /v1/chat/completions (generated test image)
    V-->>T: 200 OK
    T->>F: model_ready = true
    Note over F: GET /health reports model_ready
```

</details>

## Job API

These endpoints are reachable only inside the Docker network.

| Endpoint | Success | Purpose |
|---|---|---|
| `POST /ocr` | `202` with `job_id` | Submit a document (multipart field `file`) |
| `GET /ocr/status/{job_id}` | `200` with the job | Read progress, result or error |
| `GET /health` | `200` | API status and whether the model warm-up finished |

A job moves from `processing` to either `completed` or `failed`:

```json
{ "status": "processing", "current_page": 2, "total_pages": 3 }
```

```json
{ "status": "completed", "current_page": 3, "total_pages": 3, "text": "# Page title\n\n..." }
```

```json
{ "status": "failed", "current_page": 1, "total_pages": 1, "error": "OCR processing failed: vLLM OCR request failed." }
```

`current_page` is the page being processed, not the number of finished pages.

## Error handling

A failed OCR job is reported with HTTP `200` and `"status": "failed"`, because the status request itself succeeded. HTTP error codes are used only when the request is rejected.

| Situation | Detected by | Result |
|---|---|---|
| Too many requests | Nginx | `503` |
| Request body over 20 MB | Nginx | `413` |
| Unsupported extension or empty file | FastAPI | `400` |
| File over 20 MB | Streamlit, then FastAPI | Error message, or `413` |
| `file` field missing | FastAPI | `422` |
| Unknown job ID, for example after a restart | FastAPI | `404` |
| PDF with more than 30 pages, or an unreadable file | Worker thread | Job `failed` |
| vLLM error | OCR client | Up to 6 retries with waits of 2 s to 12 s, then job `failed` |
| Model repeats the same text | OCR client | Up to 6 retries at a higher temperature, then the last output is used |
| Backend unreachable, or a request times out | Streamlit | Connection error on the page (60 s limit for submit, 30 s for status) |

## Technologies and protocols

| Area | Technology |
|---|---|
| Frontend | Python 3.13, Streamlit, Requests |
| Backend | Python 3.12, FastAPI, Uvicorn, PyMuPDF, Pillow |
| ML inference | vLLM, vision-language OCR model, NVIDIA CUDA |
| Infrastructure | Docker Compose, Nginx 1.27, ngrok |

| Connection | Protocol |
|---|---|
| Browser → ngrok | HTTPS and secure WebSocket |
| ngrok cloud → ngrok agent | TLS tunnel opened by the agent |
| ngrok agent → Nginx → Streamlit | HTTP and WebSocket |
| Streamlit → FastAPI | HTTP: multipart upload, JSON responses |
| FastAPI worker → vLLM | HTTP and JSON, OpenAI chat completions format |

| Service | Container port | Published on the host |
|---|---|---|
| Nginx | 80 | 8080 |
| Streamlit | 8501 | No |
| FastAPI | 8002 | No |
| vLLM | 8000 | 127.0.0.1:8000 |
| ngrok inspector | 4040 | 127.0.0.1:4041 |

## Current limits

- **Jobs are held in memory.** They are lost when the backend restarts, are never removed while it runs, and require a single backend process.
- **There is no job queue.** Each upload starts its own thread. vLLM handles one sequence at a time, so simultaneous documents wait there.
- **A page refresh loses the job.** The job ID is not saved in the browser session.
- **The rate limit depends on `X-Forwarded-For`.** Requests sent directly to port 8080 without this header are not limited.

## Diagram sources

Everything is in [`docs/diagrams`](docs/diagrams).

| Files | How to edit |
|---|---|
| `*.drawio` | Open in [diagrams.net](https://app.diagrams.net/) with **File → Open from → Device**. Request arrows are animated there. |
| `sequence-*.mmd` | Any text editor or [mermaid.live](https://mermaid.live). The README contains a copy of each one. |
| `*.png`, `*.gif`, `*.mp4` | Rendered assets used by this README |

Logos belong to their respective owners.