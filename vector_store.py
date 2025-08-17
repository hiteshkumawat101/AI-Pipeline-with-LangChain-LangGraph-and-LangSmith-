"""Vector store implementation using Qdrant for storing and retrieving embeddings."""

from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, 
    Filter, FieldCondition, MatchValue
)
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from config import Config

class VectorStore:
    """Vector store implementation using Qdrant."""
    
    def __init__(self):
        """Initialize the vector store."""
        self.collection_name = Config.QDRANT_COLLECTION_NAME
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=Config.OPENAI_API_KEY
        )
        self.client = None
        self.offline_mode = False
        
        try:
            self.client = QdrantClient(
                host=Config.QDRANT_HOST,
                port=Config.QDRANT_PORT
            )
            self._ensure_collection_exists()
            print("✅ Connected to Qdrant vector database")
        except Exception as e:
            print(f"⚠️  Warning: Could not connect to Qdrant: {str(e)}")
            print("   Running in offline mode - vector search will be disabled")
            self.offline_mode = True
    
    def _ensure_collection_exists(self):
        """Ensure the collection exists, create if it doesn't."""
        if self.offline_mode:
            return
            
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=Config.EMBEDDING_DIMENSION,
                        distance=Distance.COSINE
                    )
                )
                print(f"Created collection: {self.collection_name}")
            else:
                print(f"Using existing collection: {self.collection_name}")
                
        except Exception as e:
            print(f"Error ensuring collection exists: {str(e)}")
            self.offline_mode = True
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs
        """
        if self.offline_mode:
            print("⚠️  Vector store is offline - documents cannot be added")
            return []
            
        try:
            if not documents:
                return []
            
            # Generate embeddings for all documents
            texts = [doc.page_content for doc in documents]
            embeddings = self.embeddings.embed_documents(texts)
            
            # Prepare points for insertion
            points = []
            for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
                point = PointStruct(
                    id=i,
                    vector=embedding,
                    payload={
                        "text": doc.page_content,
                        "metadata": doc.metadata,
                        "source": "pdf_document"
                    }
                )
                points.append(point)
            
            # Insert points into collection
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            print(f"Added {len(documents)} documents to vector store")
            return [str(i) for i in range(len(documents))]
            
        except Exception as e:
            print(f"Error adding documents to vector store: {str(e)}")
            return []
    
    def search_similar(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents based on a query.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            List of similar documents with scores
        """
        if self.offline_mode:
            print("⚠️  Vector store is offline - using fallback search")
            return self._fallback_search(query, top_k)
            
        try:
            # Generate embedding for the query
            query_embedding = self.embeddings.embed_query(query)
            
            # Search for similar vectors
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                with_payload=True
            )
            
            # Format results
            results = []
            for result in search_results:
                results.append({
                    "text": result.payload.get("text", ""),
                    "metadata": result.payload.get("metadata", {}),
                    "score": result.score,
                    "id": result.id
                })
            
            return results
            
        except Exception as e:
            print(f"Error searching vector store: {str(e)}")
            return self._fallback_search(query, top_k)
    
    def _fallback_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Fallback search when vector store is unavailable."""
        # Simple keyword-based fallback
        return [{
            "text": f"Fallback response for query: {query}",
            "metadata": {"source": "fallback"},
            "score": 0.5,
            "id": "fallback"
        }]
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Collection information
        """
        if self.offline_mode:
            return {
                "name": f"{self.collection_name} (OFFLINE)",
                "vector_size": Config.EMBEDDING_DIMENSION,
                "distance": "COSINE",
                "points_count": 0,
                "status": "offline"
            }
            
        try:
            collection_info = self.client.get_collection(self.collection_name)
            collection_stats = self.client.get_collection(self.collection_name)
            
            return {
                "name": collection_info.name,
                "vector_size": collection_info.config.params.vectors.size,
                "distance": collection_info.config.params.vectors.distance,
                "points_count": collection_stats.points_count if hasattr(collection_stats, 'points_count') else 0,
                "status": "online"
            }
            
        except Exception as e:
            return {
                "name": f"{self.collection_name} (ERROR)",
                "vector_size": Config.EMBEDDING_DIMENSION,
                "distance": "COSINE",
                "points_count": 0,
                "status": "error",
                "error": str(e)
            }
    
    def clear_collection(self):
        """Clear all documents from the collection."""
        if self.offline_mode:
            print("⚠️  Vector store is offline - cannot clear collection")
            return
            
        try:
            self.client.delete_collection(self.collection_name)
            self._ensure_collection_exists()
            print(f"Cleared collection: {self.collection_name}")
            
        except Exception as e:
            print(f"Error clearing collection: {str(e)}")
    
    def delete_documents(self, document_ids: List[str]):
        """
        Delete specific documents from the collection.
        
        Args:
            document_ids: List of document IDs to delete
        """
        if self.offline_mode:
            print("⚠️  Vector store is offline - cannot delete documents")
            return
            
        try:
            # Convert string IDs to integers
            ids = [int(doc_id) for doc_id in document_ids]
            
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=ids
            )
            
            print(f"Deleted {len(document_ids)} documents from vector store")
            
        except Exception as e:
            print(f"Error deleting documents: {str(e)}")
