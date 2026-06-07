import logging
from duckduckgo_search import DDGS
from src.agents.base_agent import BaseAgent
from src.core.llm_client import LLMClient
from src.core.memory import AssistantMemory

logger = logging.getLogger(__name__)

class WebAgent(BaseAgent):
    """
    Agente especialista en búsquedas web utilizando DuckDuckGo.
    Diseñado para encajar estrictamente con la estructura de BaseAgent.
    """

    def __init__(self, llm_client: LLMClient, memory: AssistantMemory):
        super().__init__(
            agent_name="web_agent",
            llm_client=llm_client,
            memory=memory
        )
        
        # Cargar el prompt de sistema específico para la web
        try:
            with open("prompts/web_agent.txt", "r") as f:
                self.system_prompt = f.read()
        except FileNotFoundError:
            self.system_prompt = "Eres un agente web estándar. Responde concisamente y usa las herramientas cuando sea necesario."
            logger.warning("Prompt de sistema para WebAgent no encontrado. Usando prompt por defecto.")


        # Definición de la herramienta compatible con la API de Ollama
        self.search_tool = {
            'type': 'function',
            'function': {
                'name': 'execute_duckduckgo_search',
                'description': 'Busca información real, noticias o datos actualizados en internet.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': 'Palabras clave específicas para la búsqueda.',
                        },
                    },
                    'required': ['query'],
                },
            },
        }

    def _raw_search(self, query: str) -> str:
        """Ejecuta el raspado de DuckDuckGo de forma totalmente local."""
        try:
            with DDGS() as ddgs:
                results = ddgs.text(query, max_results=4)
                if not results:
                    return "No se encontraron resultados en la web."
                
                formatted = []
                for r in results:
                    formatted.append(f"Título: {r['title']}\nEnlace: {r['href']}\nContenido: {r['body']}\n---")
                return "\n".join(formatted)
        except Exception as e:
            logger.error(f"Error en DuckDuckGo: {e}")
            return f"Error en el motor de búsqueda: {str(e)}"

    def run(self, task: str, context: dict | None = None) -> dict:
        """
        Implementación del método abstracto obligado por BaseAgent.
        """
        logger.info(f"WebAgent procesando tarea: {task}")
        context = context or {}
        history = context.get("conversation_history", None)

        # 1. Construir el historial inicial incluyendo el nuevo prompt de sistema
        messages = []
        # Añadir el prompt de sistema al inicio si no hay historial previo
        if not history:
            messages.append({"role": "system", "content": self.system_prompt})

        # Añadir la conversación pasada
        if history:
            messages.extend(history)

        # Añadir el input actual del usuario
        messages.append({"role": "user", "content": task})

        try:
            # 2. Primera llamada al cliente LLM pasando la definición de la herramienta
            response = self.llm.chat(
                model=self.model_key,
                messages=messages,
                tools=[self.search_tool]
            )

            # Extraer el mensaje devuelto por el cliente (más robusto)
            assistant_message = response.get("message") if isinstance(response, dict) else getattr(response, 'message', None)

            # 3. Evaluar si el modelo solicitó ejecutar la búsqueda web
            if hasattr(assistant_message, 'tool_calls') and assistant_message.tool_calls:
                for tool in assistant_message.tool_calls:
                    if tool.function.name == 'execute_duckduckgo_search':
                        search_query = tool.function.arguments.get('query')
                        logger.info(f"WebAgent ejecutando búsqueda: '{search_query}'")
                        
                        # Ejecutar la búsqueda de forma síncrona y local
                        web_results = self._raw_search(search_query)

                        # IMPORTANTE: Añadir secuencialmente la llamada y el resultado al hilo existente
                        messages.append(assistant_message)
                        messages.append({
                            "role": "tool",
                            "content": web_results,
                            "name": "execute_duckduckgo_search"
                        })

                        # 4. Segunda llamada: Enviamos todo el hilo cronológico para la síntesis final
                        final_response = self.llm.chat(
                            model=self.model_key,
                            messages=messages
                        )
                        
                        # Extraer el mensaje final
                        final_message = final_response.get("message") if isinstance(final_response, dict) else getattr(final_response, 'message', None)
                        result_text = final_message.content
                        
                        self._save_interaction(task, result_text)
                        return {
                            "agent": self.name,
                            "result": result_text,
                            "success": True,
                            "metadata": {"query": search_query, "tool_used": True}
                        }

            # Si el LLM decidió que no necesitaba internet para responder
            result_text = assistant_message.content
            self._save_interaction(task, result_text)
            
            return {
                "agent": self.name,
                "result": result_text,
                "success": True,
                "metadata": {"tool_used": False}
            }

        except Exception as e:
            logger.error(f"Fallo crítico en WebAgent: {e}")
            return {
                "agent": self.name,
                "result": f"Error en la ejecución del agente web: {str(e)}",
                "success": False,
                "metadata": {}
            }

