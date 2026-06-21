import uuid
from typing import List
import requests
from bs4 import BeautifulSoup
from rag.core.interfaces import IDocumentLoader
from rag.core.models import Document

class WebLoader(IDocumentLoader):
    def load(self, source: str) -> List[Document]:
        try:
            response = requests.get(source, timeout=10)
            response.raise_for_status()
        except requests.RequestException as e:
            raise ValueError(f"Failed to fetch webpage {source}: {e}")
            
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract text while ignoring scripts and styles
        for script in soup(["script", "style"]):
            script.extract()
            
        text = soup.get_text(separator=' ', strip=True)
        
        if not text:
            return []
            
        return [Document(
            id=str(uuid.uuid4()),
            content=text,
            metadata={"source": source, "type": "web", "title": soup.title.string if soup.title else ""}
        )]
