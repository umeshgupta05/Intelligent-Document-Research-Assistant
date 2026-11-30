# Intelligent Document Research Assistant

A local research assistant with a React interface, a FastAPI backend, and Amazon Bedrock-powered retrieval and answers. It searches uploaded documents and images, then cites the retrieved sources in its responses.

## Features

- Upload PDF, DOCX, TXT, Markdown, JPEG, and PNG files.
- Split text documents into overlapping chunks and index them in FAISS.
- Combine semantic text search with BM25 using LangChain `EnsembleRetriever`.
- Embed images with Amazon Titan Multimodal Embeddings G1 (`amazon.titan-embed-image-v1`) and retrieve them with text queries.
- Send matching images to a vision-capable Bedrock chat model as answer context.
- Retry transient graph-node failures up to three attempts and check generated responses for grounding and usefulness.
- Fall back to the model's general knowledge and Tavily web search when document context is not useful.
- Keep conversation history in a local `chat_memory.json` file.

Text and image embeddings use separate FAISS indexes because they come from different embedding models. Both indexes are held in memory; image data is retained in memory for visual answers and image previews.

## Requirements

- Python 3.10 or later.
- Node.js 20.19+ or 22.12+.
- AWS credentials configured for the AWS SDK, with access to Amazon Bedrock in the selected region.
- Bedrock model access enabled for the configured chat and embedding models.
- A Tavily API key for web-search fallback.
- A vision-capable chat model selected by `BEDROCK_MODEL_ID` to answer questions using retrieved images.

## Setup

### 1. Configure Python

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set these values in `.env`:

| Variable | Purpose |
| --- | --- |
| `AWS_REGION` | AWS region where your Bedrock models are enabled. |
| `BEDROCK_MODEL_ID` | Vision-capable Bedrock chat model used for answering, grading, and rewriting. |
| `BEDROCK_EMBEDDING_MODEL_ID` | Text embedding model. Defaults to `amazon.titan-embed-text-v2:0`. |
| `BEDROCK_IMAGE_EMBEDDING_MODEL_ID` | Multimodal embedding model. Defaults to `amazon.titan-embed-image-v1`. |
| `TAVILY_API_KEY` | API key used for web-search fallback. |

AWS authentication uses the standard AWS credential chain. Do not put AWS access keys in `.env.example` or commit them to source control.

### 2. Start the API

From the project root:

```powershell
python -m uvicorn app:app --reload
```

### 3. Start the React app

In another terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the local URL printed by Vite (usually `http://localhost:5173`). Vite proxies API requests to FastAPI on port 8000.

To serve the built frontend through FastAPI, run `npm run build` in `frontend`, then start the API from the project root.

## Project files

| File | Description |
| --- | --- |
| `app.py` | FastAPI endpoints for uploads, chat, image references, and the built frontend. |
| `frontend/` | React/Vite user interface. |
| `rag.py` | Text and image loading, embedding, indexing, and retrieval. |
| `agent.py` | LangGraph workflow for retrieval, answer generation, reflection, and web fallback. |
| `memory.py` | Local JSON-backed conversation history. |
| `requirements.txt` | Python dependencies. |

## Notes

- Uploaded document contents and image data are processed with the configured Amazon Bedrock models. Review AWS data-handling and regional requirements before using sensitive files.
- Web search requires a working `TAVILY_API_KEY`.
- Indexes and image data are in memory and are cleared when the API process restarts. Conversation history is stored locally in `chat_memory.json`.
- This prototype has no authentication or multi-user isolation; run it only in a trusted local environment.
