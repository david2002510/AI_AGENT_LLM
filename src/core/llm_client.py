"""
Cliente centralizado para Ollama.

Por qué un cliente centralizado:
- Un solo lugar para manejar errores de conexión
- Fácil de cambiar el backend (Ollama → llama.cpp → OpenAI) sin tocar agentes
- Logging centralizado de todas las llamadas al LLM
- Control de rate limiting y timeouts
"""

import json
import logging
from typing import Generator, Dict, Any
import httpx
import yaml
from pathlib import Path

logger = logging.getLogger(__name__)

class LLMClient:
    """
    Wrapper sobre la API REST de Ollama.
    
    Ollama expone una API simple en localhost:11434
    Endpoints principales:
      POST /api/generate  → completions (texto plano)
      POST /api/chat      → chat con historial de mensajes
      POST /api/embeddings → vectores de embeddings
    """

    def __init__(self, config_path: str = "config/system.yaml"):
        config = yaml.safe_load(Path(config_path).read_text())
        self.base_url = config["ollama"]["base_url"]
        self.timeout = config["ollama"]["timeout"]
        
        # httpx es como requests pero con soporte async nativo

        self.client = httpx.AsyncClient(timeout=self.timeout)
        
        # Cargamos config de modelos
        models_config = yaml.safe_load(
            Path("config/models.yaml").read_text()
        )
        self.models = models_config["models"]

    def _build_options(self, model_key: str) -> dict:
        """
        Convierte nuestra config YAML al formato que espera Ollama.
        Ollama llama 'options' a los parámetros de inferencia.
        """
        model_cfg = self.models[model_key]
        return {
            "num_gpu": model_cfg.get("num_gpu", -1),
            "num_thread": model_cfg.get("num_thread", 8),
            "temperature": model_cfg.get("temperature", 0.7),
            "num_ctx": model_cfg.get("context_window", 4096),
        }

    async def chat(
        self,
        messages: list[dict],
        model_key: str = "general",
        stream: bool = False,
    ) -> dict | Generator:
        """
        Llama al endpoint /api/chat de Ollama.
        
        Args:
            messages: Lista de dicts con 'role' y 'content'
                      Roles válidos: 'system', 'user', 'assistant'
            model_key: Clave en models.yaml ('general', 'coder', etc.)
            stream: Si True, devuelve un generator para streaming
        
        Por qué chat vs generate:
            /api/chat mantiene el formato de conversación y el modelo
            puede usar el historial para dar respuestas más coherentes.
            /api/generate es para completions de texto plano (menos común).
        """
        model_name = self.models[model_key]["name"]
        keep_alive = self.models[model_key].get("keep_alive", "5m")
        
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": stream,
            "keep_alive": keep_alive,
            "options": self._build_options(model_key),
        }
        
        logger.info(f"LLM call → model={model_name}, messages={len(messages)}")
        
        try:
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            
            if stream:
                return self._stream_response(response)
            
            result = response.json()

            # Log de tokens usados (útil para monitorear costo de recursos)
            if "eval_count" in result:
                logger.debug(
                    f"Tokens: prompt={result.get('prompt_eval_count', 0)}, "
                    f"generated={result.get('eval_count', 0)}"
                )
            
            # Devolver el objeto completo para que el agente pueda inspeccionar tool_calls
            return result
            
        except httpx.ConnectError:
            raise ConnectionError(
                "No se puede conectar a Ollama. "
                "¿Está corriendo? Ejecuta: ollama serve"
            )
        except httpx.TimeoutException:
            raise TimeoutError(
                f"Ollama tardó más de {self.timeout}s. "
                "Considera reducir el contexto o usar un modelo más pequeño."
            )

    def _stream_response(self, response: httpx.Response) -> Generator:
        """Generator que va emitiendo tokens conforme llegan."""
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                if not chunk.get("done"):
                    yield chunk["message"]["content"]
    def embed(self, text: str) -> list[float]:
        """
        Genera embeddings usando nomic-embed-text.
        
        Un embedding es un vector numérico que representa el significado
        semántico del texto. Textos similares → vectores cercanos en el espacio.
        Esto nos permite hacer búsqueda semántica en la memoria del asistente.
        """
        model_name = self.models["embeddings"]["name"]
        
        response = self.client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": model_name, "prompt": text},
        )
        response.raise_for_status()
        return response.json()["embedding"]

    async def close(self):
        await self.client.aclose()


