import base64
import json
import os
from uuid import uuid4

import boto3
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.embeddings import Embeddings
from langchain_aws import BedrockEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}

LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": lambda path: TextLoader(path, encoding="utf-8"),
    ".md": lambda path: TextLoader(path, encoding="utf-8"),
}


class TitanImageEmbeddings(Embeddings):
    def __init__(self):
        self.model_id = os.getenv("BEDROCK_IMAGE_EMBEDDING_MODEL_ID", "amazon.titan-embed-image-v1")
        self.client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))

    def _embed(self, payload):
        body = {
            **payload,
            "embeddingConfig": {"outputEmbeddingLength": 1024},
        }
        response = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(body),
            accept="application/json",
            contentType="application/json",
        )
        result = json.loads(response["body"].read())
        if result.get("message"):
            raise RuntimeError(f"Image embedding failed: {result['message']}")
        return result["embedding"]

    def embed_documents(self, texts):
        return [self._embed({"inputText": text}) for text in texts]

    def embed_query(self, text):
        return self._embed({"inputText": text})

    def embed_image(self, image):
        encoded = base64.b64encode(image).decode("utf-8")
        return self._embed({"inputImage": encoded})


class HybridRAG:
    def __init__(self, k=4):
        self.k = k
        self.embeddings = BedrockEmbeddings(
            model_id=os.getenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0"),
            region_name=os.getenv("AWS_REGION"),
        )
        self.image_embeddings = TitanImageEmbeddings()
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
        self.reset()

    def reset(self):
        self.chunks = []
        self.files = set()
        self.vector = None
        self.retriever = None
        self.image_vector = None
        self.image_entries = []
        self.image_data = {}

    def add_files(self, paths):
        new_chunks = []
        new_images = []
        new_file_names = set()
        for path in paths:
            if path.name in self.files or path.name in new_file_names:
                continue
            suffix = path.suffix.lower()
            if suffix in IMAGE_MIME_TYPES:
                image = path.read_bytes()
                image_id = uuid4().hex
                metadata = {
                    "source": path.name,
                    "kind": "image",
                    "image_id": image_id,
                    "media_type": IMAGE_MIME_TYPES[suffix],
                }
                new_images.append(
                    {
                        "source": path.name,
                        "embedding": self.image_embeddings.embed_image(image),
                        "metadata": metadata,
                        "image": image,
                    }
                )
                new_file_names.add(path.name)
                continue
            if suffix not in LOADERS:
                raise ValueError(f"Unsupported file type: {suffix}")
            docs = LOADERS[suffix](str(path)).load()
            for doc in docs:
                doc.metadata["source"] = path.name
            new_chunks += self.splitter.split_documents(docs)
            new_file_names.add(path.name)
        if new_images:
            all_images = self.image_entries + new_images
            self.image_vector = FAISS.from_embeddings(
                [(image["source"], image["embedding"]) for image in all_images],
                self.image_embeddings,
                metadatas=[image["metadata"] for image in all_images],
            )
            self.image_entries = all_images
            for image in new_images:
                self.image_data[image["metadata"]["image_id"]] = {
                    "data": image["image"],
                    "media_type": image["metadata"]["media_type"],
                    "source": image["source"],
                }
        if new_chunks:
            if self.vector is None:
                self.vector = FAISS.from_documents(new_chunks, self.embeddings)
            else:
                self.vector.add_documents(new_chunks)
            self.chunks += new_chunks
            self.retriever = self.create_retriever()
        self.files.update(new_file_names)
        return {"chunks": len(new_chunks), "images": len(new_images)}

    def create_retriever(self):
        bm25_retriever = BM25Retriever.from_documents(self.chunks, k=self.k * 3)
        vector_retriever = self.vector.as_retriever(search_kwargs={"k": self.k * 3})
        return EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
        )

    def search(self, query):
        if self.retriever is None and self.image_vector is None:
            raise RuntimeError("No documents have been indexed.")
        results = self.retriever.invoke(query) if self.retriever is not None else []
        if self.image_vector is not None:
            results += self.image_vector.similarity_search(query, k=self.k)
        return results

    def get_image(self, image_id):
        return self.image_data[image_id]
