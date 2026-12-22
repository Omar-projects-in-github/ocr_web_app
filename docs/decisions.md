# Design decisions

This document records the main design choices in the first version, what each one gives, what it costs, and when to reconsider it. For how the system works, see [architecture.md](architecture.md).

| # | Decision |
|---|---|
| 1 | [Self-host the OCR model](#1-self-host-the-ocr-model) |
| 2 | [Serve the model with vLLM in its own container](#2-serve-the-model-with-vllm-in-its-own-container) |
| 3 | [Process documents as background jobs](#3-process-documents-as-background-jobs) |
| 4 | [Use threads and memory, not a queue and database](#4-use-threads-and-memory-not-a-queue-and-database) |
| 5 | [Poll for progress](#5-poll-for-progress) |
| 6 | [Render PDFs to images, one page at a time](#6-render-pdfs-to-images-one-page-at-a-time) |
| 7 | [Build the interface with Streamlit](#7-build-the-interface-with-streamlit) |
| 8 | [Keep the OCR API private](#8-keep-the-ocr-api-private) |
| 9 | [Publish through ngrok](#9-publish-through-ngrok) |
| 10 | [Warm up the model at startup](#10-warm-up-the-model-at-startup) |

## 1. Self-host the OCR model

**Decision:** Run an open-weight vision-language OCR model on our own GPU instead of calling a commercial OCR API.

- **Gives:** No per-page fee, no document sent to an external OCR provider, and full control over model settings.
- **Costs:** Needs a GPU server and its maintenance. The model weights have their own licence, which must be checked before commercial use.
- **Measured quality on Kazakh images:** character error rate of 18.0% on 1,429 non-handwritten images and 31.9% on 150 handwritten images ([reports](../artifacts/evaluation)).
- **Reconsider when:** Another model gives a lower error rate on the same datasets.

## 2. Serve the model with vLLM in its own container

**Decision:** Run inference in a separate vLLM service. The backend calls it over an OpenAI-compatible HTTP API.

- **Gives:** The API can restart without reloading the model. The model can be replaced or moved to another machine by changing configuration. vLLM handles waiting requests.
- **Costs:** One more service to run, and images are sent over HTTP as base64, which makes them about a third larger.
- **Reconsider when:** The backend image is next rebuilt. It still uses a CUDA base and installs PyTorch, although the request path needs neither.

## 3. Process documents as background jobs

**Decision:** `POST /ocr` returns `202 Accepted` with a job ID. OCR continues in the background.

- **Gives:** No HTTP request stays open during OCR, and the user sees page-by-page progress. This matters because a document can have 30 pages and one slow page can take minutes.
- **Costs:** The client needs a second endpoint and must handle job states. A failed job is reported with HTTP `200` and `"status": "failed"`, so clients must read the body.
- **Reconsider when:** Not expected. The pattern also works with a real queue behind it.

## 4. Use threads and memory, not a queue and database

**Decision:** Each upload starts a Python thread. Job state is kept in a dictionary protected by a lock.

- **Gives:** No extra services, little code, and simple deployment. Threads suit this workload because they mostly wait for vLLM. Job queues and a database are outside the scope of the first version.
- **Costs:** Jobs are lost on restart, finished jobs stay in memory, the number of threads is not limited, and only one backend process can run.
- **Reconsider when:** Jobs must survive restarts, a second backend process is needed, or several users submit documents at the same time regularly.

## 5. Poll for progress

**Decision:** Streamlit requests the job status every second.

- **Gives:** Plain HTTP that is easy to test and debug. A status request only reads a dictionary, so it is cheap.
- **Costs:** Up to one second of delay, and one request per second for each active user. A failed status request ends the polling, and the page cannot reconnect to the job.
- **Reconsider when:** Many users are active at once, or users need to return to a running job. Server-sent events would suit the first case, and saving the job ID the second.

## 6. Render PDFs to images, one page at a time

**Decision:** PyMuPDF renders every PDF page to PNG, and each page goes through the same OCR path as an uploaded image.

- **Gives:** One OCR path for all inputs. Scanned and digital PDFs behave the same, page order is kept, and only one rendered page is in memory per job.
- **Costs:** Digital PDFs are also sent through OCR, although their text could be extracted directly. Total time grows with the number of pages. If one page fails, the whole job fails.
- **Reconsider when:** Long PDFs become common. Sending pages in parallel only helps if vLLM is also allowed to run more than one sequence.

## 7. Build the interface with Streamlit

**Decision:** Use Streamlit for the web page instead of a JavaScript frontend.

- **Gives:** The whole interface is one Python file, with upload, progress bar and download built in.
- **Costs:** Limited control over layout and behaviour. Files go to Streamlit first and then to FastAPI, so each upload is transferred twice. A WebSocket must stay open.
- **Reconsider when:** The product needs accounts, history or a custom design. The OCR API would not need to change.

## 8. Keep the OCR API private

**Decision:** Nginx forwards only to Streamlit. FastAPI has no public route.

- **Gives:** A smaller public surface. The API has no authentication, so it should not be reachable from the internet.
- **Costs:** Other applications cannot use the API directly.
- **Reconsider when:** External clients need access. Add authentication and per-client limits first.

## 9. Publish through ngrok

**Decision:** Expose the application through an ngrok tunnel. Nginx stays in front of the application for upload limits, rate limiting and WebSocket proxying.

- **Gives:** Public HTTPS without a public IP address, open inbound ports or certificate management.
- **Costs:** Depends on an external service, and visitors may see the ngrok notice page.
- **Reconsider when:** The demo becomes a permanent service. Nginx can then serve a custom domain with its own certificate.

## 10. Warm up the model at startup

**Decision:** Send one generated image to the model when the backend starts, in a background thread.

- **Gives:** The first user does not wait for the cold start, and the API is available during the warm-up.
- **Costs:** A user who arrives during the warm-up still waits. The interface does not show whether the model is ready.
- **Reconsider when:** Monitoring is added. `GET /health` already reports `model_ready`.