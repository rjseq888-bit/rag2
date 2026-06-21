import os
import uuid
from typing import List
from rag.core.interfaces import IDocumentLoader
from rag.core.models import Document

class TXTLoader(IDocumentLoader):
    def load(self, source: str) -> List[Document]:
        if not os.path.exists(source):
            raise FileNotFoundError(f"TXT file not found: {source}")
            
        with open(source, 'r', encoding='utf-8') as file:
            content = file.read()
            
        if not content.strip():
            return []
            
        return [Document(
            id=str(uuid.uuid4()),
            content=content,
            metadata={"source": source, "type": "txt"}
        )]
