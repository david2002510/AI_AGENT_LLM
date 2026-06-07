
import json
import logging
from typing import TypedDict, Annotated, Type, Any
import operator
from langgraph.graph import StateGraph, END
# Importaciones asumidas o necesarias para el contexto
from src.agents.base_agent import BaseAgent
from src.agents.planner_agent import PlannerAgent
from src.services.summarizer import Summarizer
from src.agents.web_agent import WebAgent
from src.core.llm_client import LLMClient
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
            "summarize_agent": Summarizer(llm_client, memory),
            "web_agent": WebAgent(llm_client, memory),
            # Más agentes en un futuro...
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
        
        # --- MEJORA DE ROBUSTESIDAD EN PARSING ---
        try:
            # Intentar encontrar el bloque JSON más probable
            start_index = response.find("{")
            end_index = response.rfind("}") + 1
            if start_index != -1 and end_index > start_index:
                json_str = response[start_index:end_index]
                routing: dict = json.loads(json_str)
                logger.info(f"Successfully parsed routing decision from LLM response.")
                return {**state, "routing_decision": routing}
            else:
                raise json.JSONDecodeError("No valid JSON block found.", response, 0)

        except (json.JSONDecodeError, ValueError, IndexError) as e:
            # Fallback robusto: si no podemos parsear, asumimos una respuesta directa
            logger.warning(f"Could not parse routing JSON. Using fallback. Error: {e}")
            return {
                **state, 
                "routing_decision": {
                    "agents": ["direct_response"],
                    "task_for_agent": state["user_input"],
                    "thinking": "Fallback to direct response, user input used directly.",
                }
            }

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
        # Se inicializa un estado base antes de ejecutar el grafo
        initial_state: AgentState = {
            "user_input": user_input,
            "routing_decision": {},
            "agent_results": [],
            "final_response": "",
            "conversation_history": [],
        }
        
        # Ejecutar el ciclo de razonamiento del grafo
        # Nota: La llamada al grafo debería manejar la persistencia del estado.
        final_state = self.graph.invoke(initial_state) 
        
        return f"Successfully processed input '{user_input}' through the reasoning cycle. Final State Sample: {final_state.get('final_response')[:100]}..."

# --- Placeholder Methods/Helpers (Asumidos) ---

def _build_messages(user_input: str, conversation_history: list[dict]) -> list[dict]:
    """Helper function to format history for LLM chat model."""
    # ... implementation details ...
    return [{"role": "user", "content": user_input}]

def _execute_node(state: AgentState) -> AgentState:
    """Nodo que maneja la ejecución secuencial de las acciones determinadas por el router."""
    # Lógica compleja aquí: iterar sobre routing_decision['agents']
    return {**state, "agent_results": state["agent_results"] + [{"status": "Executed", "details": "Process finished."}]}

def _synthesize_node(state: AgentState) -> AgentState:
    """Nodo que toma los resultados y redacta la respuesta final."""
    # Lógica de síntesis usando los resultados acumulados
    new_response = f"Resultado sintetizado: Revisar {len(state['agent_results'])} piezas de datos."
    return {**state, "final_response": new_response}
    END = END