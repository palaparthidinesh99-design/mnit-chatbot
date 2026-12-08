"""
Vector Store Management using ChromaDB and Pure Python Document Processing
"""
from dataclasses import dataclass, field
import os
from typing import Any
import chromadb

from config.settings import MNIT_DATA_PATH, CHROMA_PERSIST_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RETRIEVAL

DEFAULT_COLLECTION_NAME = "mnit_documents"
SEPARATORS = ("\n\n", "\n", " ", "")


@dataclass
class Document:
    """Lightweight document container replacing LangChain Document."""
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStoreRetriever:
    """Simple retriever interface wrapping ChromaVectorStore similarity search."""

    def __init__(self, vectorstore: "ChromaVectorStore", k: int = TOP_K_RETRIEVAL):
        self.vectorstore = vectorstore
        self.k = k

    def invoke(self, query: str) -> list[Document]:
        """Retrieve top-k matching documents for a query."""
        return self.vectorstore.similarity_search(query, k=self.k)


class ChromaVectorStore:
    """Direct ChromaDB wrapper without LangChain dependencies."""

    def __init__(
        self,
        persist_directory: str,
        embedding_function,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        os.makedirs(persist_directory, exist_ok=True)
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self._resolve_collection(collection_name)

    def _resolve_collection(self, preferred_name: str):
        """Return preferred collection, or fall back to an existing non-empty collection."""
        existing = [c.name for c in self.client.list_collections()]
        if preferred_name in existing:
            return self.client.get_collection(name=preferred_name)
        if existing:
            return self.client.get_collection(name=existing[0])
        return self.client.get_or_create_collection(
            name=preferred_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[Document], batch_size: int = 256) -> None:
        """Embed and store document chunks in ChromaDB."""
        if not documents:
            return

        existing_count = self.collection.count()
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            texts = [doc.page_content for doc in batch]
            metadatas = [dict(doc.metadata) if doc.metadata else {} for doc in batch]
            embeddings = self.embedding_function.embed_documents(texts)
            ids = [f"chunk_{existing_count + start + idx}" for idx in range(len(batch))]
            self.collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

    def similarity_search(self, query: str, k: int = TOP_K_RETRIEVAL) -> list[Document]:
        """Perform cosine similarity search against stored chunks."""
        count = self.collection.count()
        if count == 0 or k <= 0:
            return []

        query_embedding = self.embedding_function.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            include=["documents", "metadatas"],
        )

        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        return [
            Document(page_content=content, metadata=meta or {})
            for content, meta in zip(docs_list, metas_list)
        ]

    def as_retriever(
        self,
        search_type: str = "similarity",
        search_kwargs: dict[str, Any] | None = None,
    ) -> VectorStoreRetriever:
        """Return a retriever object compatible with `.invoke(query)`."""
        k = (search_kwargs or {}).get("k", TOP_K_RETRIEVAL)
        return VectorStoreRetriever(self, k=k)


def _read_text_file(file_path: str) -> Document:
    """Read a UTF-8 text file into a Document."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return Document(page_content=content, metadata={"source": file_path})


def load_documents(data_path: str = MNIT_DATA_PATH) -> list[Document]:
    """Load institutional text files from the data directory."""
    if not os.path.exists(data_path):
        print(f"Warning: Document path not found: {data_path}")
        return []

    if os.path.isfile(data_path):
        print(f"Loading single document: {data_path}")
        return [_read_text_file(data_path)]

    print(f"Loading TXT documents from folder: {data_path}")
    txt_files = []
    for root, _, files in os.walk(data_path):
        for filename in sorted(files):
            if filename.lower().endswith(".txt"):
                txt_files.append(os.path.join(root, filename))

    documents = [_read_text_file(path) for path in sorted(txt_files)]
    print(f"Successfully loaded {len(documents)} document(s).")
    return documents


def _merge_splits(
    splits: list[str], separator: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Merge small splits into overlapping chunks up to chunk_size."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for piece in splits:
        piece_len = len(piece)
        added_len = piece_len + (sep_len if current_parts else 0)

        if current_parts and current_len + added_len > chunk_size:
            chunks.append(separator.join(current_parts))
            # Retain trailing pieces up to chunk_overlap
            while current_parts and (
                current_len > chunk_overlap
                or current_len + piece_len + sep_len > chunk_size
            ):
                removed = current_parts.pop(0)
                current_len -= len(removed) + (sep_len if current_parts else 0)

        current_parts.append(piece)
        current_len += piece_len + (sep_len if len(current_parts) > 1 else 0)

    if current_parts:
        chunks.append(separator.join(current_parts))

    return chunks


def _recursive_split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = SEPARATORS,
) -> list[str]:
    """Recursively split text into chunks using hierarchical separators."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the first separator present in text, or fall back to ""
    separator = ""
    remaining_separators: tuple[str, ...] = ()
    for idx, sep in enumerate(separators):
        if sep == "" or sep in text:
            separator = sep
            remaining_separators = separators[idx + 1 :]
            break

    if separator == "":
        step = max(1, chunk_size - chunk_overlap)
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]

    raw_splits = [part for part in text.split(separator) if part]
    good_splits: list[str] = []
    final_chunks: list[str] = []

    for part in raw_splits:
        if len(part) <= chunk_size:
            good_splits.append(part)
        else:
            if good_splits:
                final_chunks.extend(
                    _merge_splits(good_splits, separator, chunk_size, chunk_overlap)
                )
                good_splits = []
            final_chunks.extend(
                _recursive_split_text(part, chunk_size, chunk_overlap, remaining_separators)
            )

    if good_splits:
        final_chunks.extend(
            _merge_splits(good_splits, separator, chunk_size, chunk_overlap)
        )

    return final_chunks


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks for precise vector retrieval."""
    print("Splitting documents into chunks...")
    effective_overlap = min(max(chunk_overlap, 0), max(chunk_size - 1, 0))
    chunks: list[Document] = []

    for doc in documents:
        for piece in _recursive_split_text(doc.page_content, chunk_size, effective_overlap):
            chunks.append(Document(page_content=piece, metadata=dict(doc.metadata)))

    print(f"Successfully created {len(chunks)} document chunks.")
    return chunks


def create_vector_store(
    chunks: list[Document], embeddings, persist_dir: str = CHROMA_PERSIST_DIR
) -> ChromaVectorStore:
    """Create ChromaDB vector store from document chunks."""
    print(f"Creating ChromaDB vector store at: {persist_dir}")
    vectorstore = ChromaVectorStore(
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunks)
    print("Vector store created and persisted successfully.")
    return vectorstore


def load_vector_store(
    embeddings, persist_dir: str = CHROMA_PERSIST_DIR
) -> ChromaVectorStore:
    """Load existing ChromaDB vector store."""
    print(f"Loading existing ChromaDB vector store from: {persist_dir}")
    vectorstore = ChromaVectorStore(
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    print("Vector store loaded successfully.")
    return vectorstore


def get_or_create_vector_store(
    embeddings, persist_dir: str = CHROMA_PERSIST_DIR, data_path: str = MNIT_DATA_PATH
) -> ChromaVectorStore:
    """Get vector store if exists, otherwise create it from source documents."""
    if os.path.exists(persist_dir) and len(os.listdir(persist_dir)) > 0:
        return load_vector_store(embeddings, persist_dir)

    print("No vector store found. Creating new vector store...")
    documents = load_documents(data_path)
    if not documents:
        raise ValueError(f"No documents found at {data_path} to initialize vector store.")
    chunks = split_documents(documents)
    return create_vector_store(chunks, embeddings, persist_dir)
