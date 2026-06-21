import os
import csv
import uuid
from typing import List
from rag.core.interfaces import IDocumentLoader
from rag.core.models import Document

class CSVLoader(IDocumentLoader):
    def load(self, source: str) -> List[Document]:
        if not os.path.exists(source):
            raise FileNotFoundError(f"CSV file not found: {source}")
            
        documents = []
        with open(source, mode='r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for i, row in enumerate(reader):
                # Convert the row dictionary into a formatted string
                content = ", ".join([f"{k}: {v}" for k, v in row.items() if v])
                if content.strip():
                    doc = Document(
                        id=str(uuid.uuid4()),
                        content=content,
                        metadata={"source": source, "row": i + 1, "type": "csv"}
                    )
                    documents.append(doc)
        return documents
