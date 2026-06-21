from rag.core.interfaces import IDocumentLoader
from rag.providers.loaders.pdf_loader import PDFLoader
from rag.providers.loaders.txt_loader import TXTLoader
from rag.providers.loaders.csv_loader import CSVLoader
from rag.providers.loaders.web_loader import WebLoader

class LoaderFactory:
    @staticmethod
    def get_loader(source: str) -> IDocumentLoader:
        """Returns the appropriate document loader based on the source."""
        if source.startswith("http://") or source.startswith("https://"):
            return WebLoader()
            
        extension = source.split('.')[-1].lower()
        if extension == "pdf":
            return PDFLoader()
        elif extension == "txt":
            return TXTLoader()
        elif extension == "csv":
            return CSVLoader()
        else:
            raise ValueError(f"Unsupported file type or source: {source}")
