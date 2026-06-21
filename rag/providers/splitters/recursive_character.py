import uuid
from typing import List
from rag.core.interfaces import ITextSplitter
from rag.core.models import Document, Chunk

class RecursiveCharacterTextSplitter(ITextSplitter):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", " ", ""]

    def split(self, documents: List[Document]) -> List[Chunk]:
        chunks = []
        for doc in documents:
            text_chunks = self._split_text(doc.content, self.separators)
            for i, text in enumerate(text_chunks):
                chunk = Chunk(
                    id=str(uuid.uuid4()),
                    document_id=doc.id,
                    content=text,
                    metadata={**doc.metadata, "chunk_index": i}
                )
                chunks.append(chunk)
        return chunks

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively splits text."""
        final_chunks = []
        separator = separators[-1]
        for s in separators:
            if s == "":
                separator = s
                break
            if s in text:
                separator = s
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        good_splits = []
        for s in splits:
            if s:
                good_splits.append(s)

        current_chunk_text = ""
        for s in good_splits:
            if len(current_chunk_text) + len(s) + len(separator) > self.chunk_size and current_chunk_text:
                final_chunks.append(current_chunk_text.strip())
                # Handle overlap
                if self.chunk_overlap > 0:
                    current_chunk_text = current_chunk_text[-self.chunk_overlap:] + separator + s
                else:
                    current_chunk_text = s
            else:
                if current_chunk_text:
                    current_chunk_text += separator + s
                else:
                    current_chunk_text = s

        if current_chunk_text:
            final_chunks.append(current_chunk_text.strip())

        return final_chunks
