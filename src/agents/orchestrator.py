"""
El orquestador es el cerebro del sistema.

Responsabilidades:
1. Recibir el input del usuario
2. Decidir qué agente(s) usar (routing)
3. Ejecutar los agentes (secuencial o paralelo)
4. Consolidar y devolver la respuesta final

Por qué LangGraph para el estado:
LangGraph usa un grafo dirigido donde cada nodo es una función.
El "estado" se pasa entre nodos, permitiendo que los agentes
compartan información y el orquestador tome decisiones basadas
en resultados parciales.
"""

import json
import logging
from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END

from src.agents.base_agent import BaseAgent
from src.agents.code_agent import CodeAgent
from src.agents.web_agent import WebAgent
from src.agents.file_agent import FileAgent
from src.agents.system_agent import SystemAgent
from src.core.llm_client import OllamaClient
from src.core.memory import AssistantMemory


logger = logging.getLogger(__name__)


# TypedDict define la estructura del estado que viaja por el grafo
# Annotated[list, operator.add] significa que si dos nodos escriben
# a 'messages', se concatenan en lugar de sobreescribirse
class AgentState(TypedDict):
    user_input: str
    routing_decision: dict
    agent_results: Annotated[list[dict], operator.add]
    final_response: str
    conversation_history: list[dict]


class Orchestrator(BaseAgent):
    """
    Orquestador central del sistema multi-agente.
    Construye y ejecuta el grafo de LangGraph.
    """

    def __init__(self, llm_client: OllamaClient, memory: AssistantMemory):
        super().__init__("orchestrator", llm_client, memory)
        
        # Instanciar todos los agentes especializados
        # Todos comparten el mismo llm_client y memory
        self.agents = {
            "code_agent": CodeAgent(llm_client, memory),
            "web_agent": WebAgent(llm_client, memory),
            "file_agent": FileAgent(llm_client, memory),
            "system_agent": SystemAgent(llm_client, memory),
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
        
        Le pedimos al LLM que responda en JSON para poder
        parsear su decisión programáticamente.
        """
        logger.info("Routing request...")
        
        messages = self._build_messages(
            state["user_input"],
            conversation_history=state.get("conversation_history", []),
        )
        
        response = self.llm.chat(messages, model_key=self.model_key)
        
        # Parsear la decisión del LLM
        try:
            # Extraer JSON de la respuesta (el LLM a veces agrega texto extra)
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            json_str = response[json_start:json_end]
            routing = json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            # Fallback: si no podemos parsear, respuesta directa
            logger.warning(f"Could not parse routing JSON: {response}")
            routing = {
                "agents": ["direct_response"],
                "task_for_agent": state["user_input"],
                "thinking": "Fallback to direct response",
            }
        
        logger.info(f"Routing decision: {routing.get('agents', [])}")
        return {**state, "routing_decision": routing}

    def _execute_node(self, state: AgentState) -> AgentState:
        """
        Nodo de ejecución: corre los agentes seleccionados.
        
        Si routing_decision tiene parallel=True, ejecutaríamos
        con ThreadPoolExecutor. Por simplicidad, aquí es secuencial.
        """
        routing = state["routing_decision"]
        selected_agents = routing.get("agents", ["direct_response"])
        task = routing.get("task_for_agent", state["user_input"])
        
        results = []
        
        for agent_name in selected_agents:
            if agent_name == "direct_response":
                # El orquestador responde directamente sin delegar
                messages = [
                    {"role": "system", "content": "Eres un asistente útil y conciso."},
                    {"role": "user", "content": state["user_input"]},
                ]
                response = self.llm.chat(messages, model_key=self.model_key)
                results.append({
                    "agent": "direct_response",
                    "result": response,
                    "success": True,
                })
            elif agent_name in self.agents:
                logger.info(f"Executing agent: {agent_name}")
                result = self.agents[agent_name].run(
                    task=task,
                    context={"original_query": state["user_input"]},
                )
                results.append(result)
            else:
                logger.error(f"Unknown agent: {agent_name}")
        
        return {**state, "agent_results": results}

    def _synthesize_node(self, state: AgentState) -> AgentState:
        """
        Nodo de síntesis: si múltiples agentes respondieron,
        consolida en una respuesta coherente.
        """
        results = state["agent_results"]
        
        if len(results) == 1:
            # Solo un agente: su respuesta ES la respuesta final
            final = results[0]["result"]
        else:
            # Múltiples agentes: sintetizar
            combined = "\n\n".join(
                f"[{r['agent']}]: {r['result']}" 
                for r in results if r["success"]
            )
            messages = [
                {
                    "role": "system",
                    "content": "Sintetiza las siguientes respuestas de agentes en una respuesta coherente y bien estructurada para el usuario.",
                },
                {"role": "user", "content": combined},
            ]
            final = self.llm.chat(messages, model_key=self.model_key)
        
        # Guardar en memoria para contexto futuro
        self._save_interaction(state["user_input"], final)
        
        return {**state, "final_response": final}

    def run(self, task: str, context: dict | None = None) -> dict:
        """Implementación del método abstracto de BaseAgent."""
        initial_state: AgentState = {
            "user_input": task,
            "routing_decision": {},
            "agent_results": [],
            "final_response": "",
            "conversation_history": context.get("history", []) if context else [],
        }
        
        final_state = self.graph.invoke(initial_state)
        
        return {
            "agent": "orchestrator",
            "result": final_state["final_response"],
            "success": True,
            "metadata": {
                "routing": final_state["routing_decision"],
                "agents_used": [r["agent"] for r in final_state["agent_results"]],
            },
        }