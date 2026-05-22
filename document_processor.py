import asyncio
from typing import List, Dict, Any
from pathlib import Path
import hashlib
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma, FAISS
from loguru import logger


class DocumentProcessor:
    def __init__(self, config, io_layer):
        self.config = config
        self.io_layer = io_layer
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        self.reranker = None
        self._init_vector_store()

    def _get_reranker(self):
        if self.reranker is None and self.config.ENABLE_RE_RANKING:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)
            except Exception as e:
                logger.warning(f"重排序模型加载失败，跳过重排序: {e}")
        return self.reranker

    async def rerank_results(self, query: str, documents: List, top_k: int = 3) -> List:
        reranker = self._get_reranker()
        if not reranker or len(documents) <= top_k:
            return documents

        pairs = [[query, doc.page_content] for doc in documents]
        scores = await asyncio.get_event_loop().run_in_executor(
            None, reranker.predict, pairs
        )
        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored[:top_k]]

    def _init_vector_store(self):
        if self.config.VECTOR_STORE_TYPE == "chroma":
            self.vector_store = Chroma(
                collection_name="knowledge_base",
                persist_directory=str(self.config.VECTOR_DIR / "chroma"),
                embedding_function=self.io_layer.embeddings,
            )
        else:
            self.vector_store = FAISS(
                embedding_function=self.io_layer.embeddings,
                index=None,
            )

    async def load_document(self, file_path: Path) -> List:
        file_ext = file_path.suffix.lower()
        loaders = {
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".txt": TextLoader,
        }
        loader_class = loaders.get(file_ext)
        if not loader_class:
            raise ValueError(f"不支持的文件类型: {file_ext}")
        loop = asyncio.get_event_loop()
        loader = loader_class(str(file_path))
        documents = await loop.run_in_executor(None, loader.load)
        for doc in documents:
            doc.metadata["source"] = str(file_path)
            doc.metadata["file_name"] = file_path.name
        return documents

    async def process_documents(self, documents: List) -> List:
        loop = asyncio.get_event_loop()
        chunks = await loop.run_in_executor(
            None, self.text_splitter.split_documents, documents
        )
        logger.info(f"文档分割完成: {len(documents)} -> {len(chunks)} chunks")
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        embeddings = await self.io_layer.batch_embedding(texts)
        await self._add_to_vector_store(texts, embeddings, metadatas)
        return chunks

    async def _add_to_vector_store(
        self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict]
    ):
        if self.config.VECTOR_STORE_TYPE == "chroma":
            ids = [
                hashlib.md5(f"{texts[i]}{metadatas[i]}".encode()).hexdigest()
                for i in range(len(texts))
            ]
            for i, (text, metadata) in enumerate(zip(texts, metadatas)):
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda i=i: self.vector_store.add_texts(
                        texts=[text],
                        metadatas=[metadata],
                        ids=[ids[i]],
                    ),
                )

    async def hybrid_search(self, query: str, top_k: int = 5) -> List:
        results = await self.vector_store.asimilarity_search_with_relevance_scores(
            query, k=top_k
        )
        docs = []
        for doc, score in results:
            doc.metadata["relevance_score"] = float(score)
            setattr(doc, "score", float(score))
            docs.append(doc)

        if self.config.ENABLE_RE_RANKING:
            docs = await self.rerank_results(query, docs, top_k=top_k)
        return docs

    def _compute_hash(self, file_path: Path) -> str:
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
