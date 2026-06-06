"""
Memoria persistente del asistente usando ChromaDB.

ChromaDB es una base de datos vectorial que corre completamente local.
Piénsalo como una base de datos donde en lugar de buscar por ID o texto exacto,
buscas por SIMILITUD SEMÁNTICA.

Ejemplo:
  Guardaste: "El usuario prefiere Python sobre JavaScript"
  Consultas: "¿qué lenguaje le gusta al usuario?"
  → ChromaDB encuentra el recuerdo aunque las palabras sean distintas
"""

import logging
from datetime import datetime
import chromadb
from chromadb.config import Settings
import yaml
from pathlib import Path

from src.core.llm_client import OllamaClient


logger = logging.getLogger(__name__)


class AssistantMemory:
    """
    Memoria semántica persistente entre sesiones.
    
    Flujo de uso:
    1. save() → convierte texto a embedding → guarda en ChromaDB
    2. recall() → convierte query a embedding → busca los más similares
    """

    def __init__(self, llm_client: OllamaClient):
        config = yaml.safe_load(Path("config/system.yaml").read_text())
        mem_cfg = config["memory"]
        
        self.llm = llm_client
        self.max_results = mem_cfg["max_results"]
        
        # Cliente de ChromaDB en modo persistente (guarda en disco)
        self.chroma = chromadb.PersistentClient(
            path=mem_cfg["path"],
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Una "collection" es como una tabla en SQL
        # get_or_create evita errores si ya existe de sesiones anteriores
        self.collection = self.chroma.get_or_create_collection(
            name=mem_cfg["collection_name"],
            # cosine similarity es mejor que euclidean para texto
            metadata={"hnsw:space": "cosine"},
        )
        
        logger.info(
            f"Memory initialized. "
            f"Stored memories: {self.collection.count()}"
        )

    def save(self, content: str, metadata: dict | None = None) -> str:
        """
        Guarda un recuerdo en la memoria persistente.
        
        Args:
            content: El texto a recordar
            metadata: Info adicional (agente que lo generó, tipo, etc.)
        
        Returns:
            ID del recuerdo guardado
        """
        # Generamos un ID único basado en timestamp
        memory_id = f"mem_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        # El embedding convierte el texto en un vector de ~768 dimensiones
        embedding = self.llm.embed(content)
        
        # metadata nos permite filtrar recuerdos después
        meta = {
            "timestamp": datetime.now().isoformat(),
            "agent": "unknown",
            **(metadata or {}),
        }
        
        self.collection.add(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[meta],
        )
        
        logger.debug(f"Memory saved: {memory_id}")
        return memory_id

    def recall(
        self, 
        query: str, 
        n_results: int | None = None,
        agent_filter: str | None = None,
    ) -> list[dict]:
        """
        Recupera recuerdos relevantes para una consulta.
        
        Args:
            query: La pregunta o contexto actual
            n_results: Cuántos recuerdos recuperar (default: config)
            agent_filter: Solo recuerdos de un agente específico
        
        Returns:
            Lista de dicts con 'content', 'metadata', 'relevance_score'
        """
        if self.collection.count() == 0:
            return []
        
        query_embedding = self.llm.embed(query)
        n = n_results or self.max_results
        
        # Filtro opcional por agente
        where = {"agent": agent_filter} if agent_filter else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        
        memories = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # distance en cosine va de 0 (idéntico) a 2 (opuesto)
            # convertimos a score de relevancia 0-1
            relevance = 1 - (distance / 2)
            
            # Solo incluir recuerdos con relevancia mínima
            if relevance > 0.5:
                memories.append({
                    "content": doc,
                    "metadata": meta,
                    "relevance_score": round(relevance, 3),
                })
        
        return sorted(memories, key=lambda x: x["relevance_score"], reverse=True)