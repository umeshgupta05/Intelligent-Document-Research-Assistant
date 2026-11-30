import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import Agent
from memory import ChatMemory
from rag import IMAGE_MIME_TYPES, LOADERS, HybridRAG

load_dotenv()

rag = HybridRAG()
memory = ChatMemory()
agent = Agent(rag, memory)
app = FastAPI(title="Intelligent Document Research Assistant")


class ChatRequest(BaseModel):
    question: str


@app.get("/api/state")
def get_state():
    return {"files": sorted(rag.files), "messages": memory.messages}


@app.post("/api/documents")
async def index_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one file.")

    supported_extensions = set(LOADERS) | set(IMAGE_MIME_TYPES)
    with tempfile.TemporaryDirectory() as temp_dir:
        paths = []
        for index, upload in enumerate(files):
            filename = Path(upload.filename or "").name
            extension = Path(filename).suffix.lower()
            if not filename or extension not in supported_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename or 'unnamed file'}",
                )
            path = Path(temp_dir) / str(index) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(await upload.read())
            paths.append(path)

        try:
            added = rag.add_files(paths)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"added": added, "files": sorted(rag.files)}


@app.post("/api/documents/clear")
def clear_documents():
    rag.reset()
    return {"files": []}


@app.get("/api/images/{image_id}")
def get_image(image_id: str):
    try:
        image = rag.get_image(image_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Image not found.") from exc
    return Response(content=image["data"], media_type=image["media_type"])


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")
    result = agent.run(question)
    memory.add("user", question)
    memory.add("assistant", result["answer"], result["source"])
    return result


@app.post("/api/chat/clear")
def clear_chat():
    memory.clear()
    return {"messages": []}


frontend_dist = Path(__file__).parent / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
