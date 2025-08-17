"""PDF processor for extracting and processing text from PDF documents."""

import os
from typing import List, Dict, Any
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class PDFProcessor:
    """Processor for extracting and chunking text from PDF documents."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the PDF processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text content from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text content
        """
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            if not pdf_path.lower().endswith('.pdf'):
                raise ValueError(f"File is not a PDF: {pdf_path}")
            
            reader = PdfReader(pdf_path)
            text = ""
            
            for page in reader.pages:
                text += page.extract_text() + "\n"
            
            return text.strip()
            
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def chunk_text(self, text: str) -> List[Document]:
        """
        Split text into chunks for processing.
        
        Args:
            text: Text to be chunked
            
        Returns:
            List of Document objects
        """
        try:
            if not text.strip():
                raise ValueError("Text cannot be empty")
            
            chunks = self.text_splitter.split_text(text)
            documents = []
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "chunk_id": i,
                        "chunk_size": len(chunk),
                        "source": "pdf_document"
                    }
                )
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            raise Exception(f"Error chunking text: {str(e)}")
    
    def process_pdf(self, pdf_path: str) -> List[Document]:
        """
        Process a PDF file and return chunked documents.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of chunked Document objects
        """
        try:
            text = self.extract_text_from_pdf(pdf_path)
            documents = self.chunk_text(text)
            
            return documents
            
        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")
    
    def get_document_summary(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Get a summary of processed documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            Summary information about the documents
        """
        try:
            total_chunks = len(documents)
            total_characters = sum(len(doc.page_content) for doc in documents)
            avg_chunk_size = total_characters / total_chunks if total_chunks > 0 else 0
            
            return {
                "total_chunks": total_chunks,
                "total_characters": total_characters,
                "average_chunk_size": round(avg_chunk_size, 2),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap
            }
            
        except Exception as e:
            raise Exception(f"Error generating document summary: {str(e)}")
