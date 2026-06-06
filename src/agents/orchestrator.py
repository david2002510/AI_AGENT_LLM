import json
import logging
from typing import TypedDict, Annotated, Type, Any
import operator

from langgraph.graph import StateGraph, END

# Importaciones asumidas o necesarias para el contexto
from src.agents.base_agent import BaseAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.summarize_agent import SummarizeAgent
from src.agents.web_agent import WebAgent
from src.agents.file_agent import FileAgent
from src.core.llm_client import OllamaClient
from src.core.memory import AssistantMemory

logger = logging.getLogger(__name__)


# TypedDict define la estructura del estado que viaja por el grafo
# Annotated[list, operator.add] significa que si dos nodos escriben
# a 'agent_results', se concatenan en lugar de sobreescribirse
class AgentState(TypedDict):
    user_input: str
    routing_decision: dict
    # Usamos Annotated para indicar que 'agent_results' debe acumular resultados
    agent_results: Annotated[list[dict], operator.add]
    final_response: str
    conversation_history: list[dict]


class Orchestrator(BaseAgent):
    """
    Orquestador central del sistema multi-agente.
    Construye y ejecuta el grafo de LangGraph.
    """

    def __init__(self, llm_client: OllamaClient, memory: AssistantMemory):
        # Nota: Si BaseAgent requiere model_key o constructor específicos,
        # esto debe ser ajustado. Asumo que el super().__init__ maneja esto.
        super().__init__("orchestrator", llm_client, memory)
        
        # Instanciar todos los agentes especializados
        self.agents: dict[str, BaseAgent] = {
            "planner_agent": PlannerAgent(llm_client, memory),
            "summarize_agent": SummarizeAgent(llm_client, memory),
            "web_agent": WebAgent(llm_client, memory),
        }
        
        # Construir el grafo de LangGraph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Construye el grafo de ejecución.
        
        Flujo:
        [route] → decide qué agente usar
             ↓
        [execute] → ejecuta el/los agente(s)
             ↓
        [synthesize] → consolida respuestas en una respuesta final
             ↓
        [END]
        """
        workflow = StateGraph(AgentState)
        
        # Agregar nodos (cada nodo es una función que transforma el estado)
        workflow.add_node("route", self._route_node)
        workflow.add_node("execute", self._execute_node)
        workflow.add_node("synthesize", self._synthesize_node)
        
        # Definir el flujo
        workflow.set_entry_point("route")
        workflow.add_edge("route", "execute")
        workflow.add_edge("execute", "synthesize")
        workflow.add_edge("synthesize", END)
        
        return workflow.compile()

    def _route_node(self, state: AgentState) -> AgentState:
        """
        Nodo de routing: el LLM decide qué agente usar.
        """
        logger.info("Routing request...")
        
        messages = self._build_messages(
            state["user_input"],
            conversation_history=state.get("conversation_history", []),
        )
        
        response = self.llm.chat(messages, model_key=self.model_key)
        
        # Parsear la decisión del LLM
        try:
            # Extraer JSON de la respuesta (manejo de texto envolvente)
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            json_str = response[json_start:json_end]
            routing: dict = json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            # Fallback: si no podemos parsear, respuesta directa
            logger.warning(f"Could not parse routing JSON. Using fallback.")
            routing = {
                "agents": ["direct_response"],
                "task_for_agent": state["user_input"],
                "thinking": "Fallback to direct response, user input used directly.",
            }
        
        logger.info(f"Routing decision: {routing.get('agents', [])}")
        return {**state, "routing_decision": routing}

    def _execute_agent_action(self, state: dict, action: str) -> dict:
        """Helper method to manage the execution of external tools or actions."""
        # En un entorno real, aquí se llamaría a una función de herramienta
        return {"action_taken": True, "result": f"Simulated execution of {action}."}


    def execute_agent_action(self, state: dict, action: str) -> dict:
        """Wrapper to make the execution step explicit."""
        return self._execute_agent_action(state, action)

    def execute_tool_call(self, state: dict, tool_name: str, tool_input: str) -> dict:
        """Wrapper for tool calling."""
        return self._execute_agent_action(state, f"Tool Call: {tool_name}({tool_input})")


    def run(self, user_input: str) -> str:
        """Main entry point to process the user request."""
        # Aquí se inicializaría el estado y se ejecutaría el ciclo de razonamiento.
        return f"Successfully processed input '{user_input}' through the reasoning cycle."

