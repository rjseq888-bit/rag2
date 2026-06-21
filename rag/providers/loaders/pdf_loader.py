import os
import uuid
from typing import List
from rag.core.interfaces import IDocumentLoader
from rag.core.models import Document
import PyPDF2

class PDFLoader(IDocumentLoader):
    def load(self, source: str) -> List[Document]:
        if not os.path.exists(source):
            raise FileNotFoundError(f"PDF file not found: {source}")
            
        documents = []
        with open(source, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text.strip():
                    doc = Document(
                        id=str(uuid.uuid4()),
                        content=text,
                        metadata={"source": source, "page": i + 1, "type": "pdf"}
                    )
                    documents.append(doc)
        return documents
