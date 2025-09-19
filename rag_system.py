"""
Sistema RAG básico para el chatbot con Qwen2.5
"""

import os
import pickle
from typing import List, Dict, Any
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import (
    PyPDFLoader, 
    TextLoader, 
    DirectoryLoader
)
from sentence_transformers import SentenceTransformer
import numpy as np

class RAGSystem:
    def __init__(self, 
                 collection_name: str = "chatbot_docs",
                 persist_directory: str = "./chroma_db",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Inicializar ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        
        # Cargar modelo de embeddings
        print(f"Cargando modelo de embeddings: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Configurar text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Obtener o crear colección
        try:
            self.collection = self.chroma_client.get_collection(name=collection_name)
            print(f"Colección '{collection_name}' cargada")
        except:
            self.collection = self.chroma_client.create_collection(name=collection_name)
            print(f"Colección '{collection_name}' creada")
    
    def load_documents_from_directory(self, directory_path: str, 
                                    file_types: List[str] = [".txt", ".pdf", ".md"]):
        """Carga documentos desde un directorio"""
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            print(f"El directorio {directory_path} no existe")
            return documents
        
        for file_type in file_types:
            files = list(directory.glob(f"**/*{file_type}"))
            print(f"Encontrados {len(files)} archivos {file_type}")
            
            for file_path in files:
                try:
                    if file_type == ".pdf":
                        loader = PyPDFLoader(str(file_path))
                    else:
                        loader = TextLoader(str(file_path), encoding='utf-8')
                    
                    docs = loader.load()
                    documents.extend(docs)
                    print(f"Cargado: {file_path.name}")
                    
                except Exception as e:
                    print(f"Error cargando {file_path}: {str(e)}")
        
        return documents
    
    def load_text_directly(self, text: str, metadata: Dict[str, Any] = None):
        """Carga texto directamente"""
        from langchain.docstore.document import Document
        
        if metadata is None:
            metadata = {"source": "direct_input"}
        
        doc = Document(page_content=text, metadata=metadata)
        return [doc]
    
    def process_and_store_documents(self, documents: List[Any]):
        """Procesa documentos y los almacena en ChromaDB"""
        if not documents:
            print("No hay documentos para procesar")
            return
        
        print(f"Procesando {len(documents)} documentos...")
        
        # Dividir documentos en chunks
        all_chunks = []
        for doc in documents:
            chunks = self.text_splitter.split_documents([doc])
            all_chunks.extend(chunks)
        
        print(f"Creados {len(all_chunks)} chunks")
        
        # Generar embeddings
        texts = [chunk.page_content for chunk in all_chunks]
        embeddings = self.embedding_model.encode(texts)
        
        # Preparar metadatos
        metadatas = []
        ids = []
        
        for i, chunk in enumerate(all_chunks):
            chunk_id = f"chunk_{i}_{hash(chunk.page_content)}"
            ids.append(chunk_id)
            
            metadata = chunk.metadata.copy()
            metadata['chunk_index'] = i
            metadatas.append(metadata)
        
        # Almacenar en ChromaDB
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Almacenados {len(all_chunks)} chunks en la base de datos")
    
    def search_similar_documents(self, query: str, n_results: int = 3):
        """Busca documentos similares a la consulta"""
        # Generar embedding de la consulta
        query_embedding = self.embedding_model.encode([query])
        
        # Buscar en ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        
        # Formatear resultados
        relevant_docs = []
        if results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                relevant_docs.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'score': results['distances'][0][i] if results['distances'] else 0
                })
        
        return relevant_docs
    
    def get_context_for_query(self, query: str, max_context_length: int = 2000):
        """Obtiene contexto relevante para una consulta"""
        relevant_docs = self.search_similar_documents(query, n_results=5)
        
        context = ""
        for doc in relevant_docs:
            if len(context) + len(doc['content']) > max_context_length:
                break
            context += doc['content'] + "\n\n"
        
        return context.strip()
    
    def get_collection_stats(self):
        """Obtiene estadísticas de la colección"""
        count = self.collection.count()
        return {
            'total_documents': count,
            'collection_name': self.collection_name
        }

# Función de utilidad para inicializar el sistema
def initialize_rag_system(data_directory: str = "./data"):
    """Inicializa el sistema RAG con datos de un directorio"""
    rag = RAGSystem()
    
    # Verificar si ya hay datos
    stats = rag.get_collection_stats()
    if stats['total_documents'] > 0:
        print(f"Sistema RAG ya inicializado con {stats['total_documents']} documentos")
        return rag
    
    # Cargar documentos si el directorio existe
    if os.path.exists(data_directory):
        documents = rag.load_documents_from_directory(data_directory)
        if documents:
            rag.process_and_store_documents(documents)
        else:
            print(f"No se encontraron documentos en {data_directory}")
    else:
        print(f"Directorio {data_directory} no existe. Créalo y agrega tus documentos.")
    
    return rag