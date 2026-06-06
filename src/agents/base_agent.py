"""
Clase base abstracta para todos los agentes.

Por qué una clase base:
- Todos los agentes comparten comportamiento común (cargar prompt, llamar LLM)
- Si cambiamos el cliente LLM, lo cambiamos en UN lugar
- Fuerza una interfaz consistente: todos los agentes tienen run()
- Facilita el testing: puedes mockear el LLM en el base_agent
"""

from abc import ABC, abstractmethod
from pathlib import Path
import logging
import yaml

from src.core.llm_client import OllamaClient
from src.core.memory import AssistantMemory


logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Clase base abstracta para todos los agentes del sistema.
    
    ABC = Abstract Base Class. Significa que NO puedes instanciar
    BaseAgent directamente, debes heredar de él e implementar run().
    Esto es un patrón de diseño llamado "Template Method".
    """

    def __init__(
        self,
        agent_name: str,
        llm_client: OllamaClient,
        memory: AssistantMemory,
    ):
        self.name = agent_name
        self.llm = llm_client
        self.memory = memory
        
        # Cargar config del agente desde YAML
        agents_config = yaml.safe_load(
            Path("config/agents.yaml").read_text()
        )
        self.config = agents_config["agents"][agent_name]
        self.model_key = self.config["model"]
        
        # Cargar el prompt del agente desde archivo .txt
        prompt_path = Path(f"prompts/{agent_name}.txt")
        if prompt_path.exists():
            self.system_prompt = prompt_path.read_text().strip()
        else:
            self.system_prompt = f"Eres el agente {agent_name}."
            logger.warning(f"No prompt file found for {agent_name}")
        
        logger.info(f"Agent '{agent_name}' initialized with model '{self.model_key}'")

    def _build_messages(
        self, 
        user_input: str,
        conversation_history: list[dict] | None = None,
        inject_memories: bool = True,
    ) -> list[dict]:
        """
        Construye la lista de mensajes para enviar al LLM.
        
        El formato de mensajes de Ollama (compatible con OpenAI):
        [
            {"role": "system", "content": "..."},   # Instrucciones del agente
            {"role": "user", "content": "..."},      # Mensaje del usuario
            {"role": "assistant", "content": "..."},  # Respuesta anterior
            ...
        ]
        
        inject_memories: Si True, recupera recuerdos relevantes y los
        inyecta en el system prompt para dar contexto al LLM.
        """
        messages = []
        
        # 1. System prompt (instrucciones del agente)
        system_content = self.system_prompt
        
        # 2. Inyectar memoria relevante si existe
        if inject_memories:
            memories = self.memory.recall(user_input, agent_filter=self.name)
            if memories:
                memory_text = "\n".join(
                    f"- {m['content']}" for m in memories
                )
                system_content += (
                    f"\n\nCONTEXTO RELEVANTE DE SESIONES ANTERIORES:\n"
                    f"{memory_text}"
                )
        
        messages.append({"role": "system", "content": system_content})
        
        # 3. Historial de conversación (para contexto multi-turn)
        if conversation_history:
            messages.extend(conversation_history)
        
        # 4. Mensaje actual del usuario
        messages.append({"role": "user", "content": user_input})
        
        return messages

    @abstractmethod
    def run(self, task: str, context: dict | None = None) -> dict:
        """
        Método principal que cada agente DEBE implementar.
        
        Args:
            task: La tarea a realizar
            context: Información adicional del orquestador
        
        Returns:
            dict con al menos:
            {
                "agent": nombre del agente,
                "result": resultado de la tarea,
                "success": bool,
                "metadata": info adicional opcional
            }
        """
        pass

    def _save_interaction(self, task: str, result: str):
        """Guarda la interacción en memoria para sesiones futuras."""
        self.memory.save(
            content=f"Tarea: {task}\nResultado: {result[:200]}...",
            metadata={"agent": self.name, "type": "interaction"},
        )