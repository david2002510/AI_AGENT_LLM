# src/agents/planner_agent.py

from base_agent import BaseAgent
import json

class PlannerAgent(BaseAgent):
    """
    Agente especializado en la descomposición de tareas complejas.
    Su objetivo es recibir una meta ambiciosa del usuario y transformarla 
    en una secuencia lógica de pasos accionables que otros agentes puedan ejecutar.
    """
    def __init__(self):
        super().__init__("planning_agent", "Planificador de Tareas")
        # Aquí se podría inicializar con un prompt específico si fuera necesario
        pass

    def execute(self, user_query: str, context: dict = None) -> dict:
        """
        Analiza la consulta y genera un plan paso a paso.
        :param user_query: La solicitud original del usuario.
        :param context: Contexto adicional (ej. resultados web previos).
        :return: Un diccionario que contiene el plan estructurado.
        """
        print("--- Ejecutando PlannerAgent: Descomponiendo la tarea ---")
        
        # Este prompt debe ser muy específico para la LLM subyacente.
        prompt_template = f"""
        Eres un experto arquitecto de procesos. Tu tarea es tomar la siguiente meta y descomponerla en pasos lógicos, 
        accionables y secuenciales. No debes responder con prosa; debes responder SOLO con un objeto JSON que contenga la siguiente estructura:
        
        {{
          "plan_title": "Título descriptivo del plan",
          "steps": [
            {{"step_number": 1, "action": "Instrucción detallada y específica para un agente secundario (ej. web_agent o direct_response)", "expected_output": "Descripción de lo que se espera obtener de este paso."}},
            {{"step_number": 2, "action": "Instrucción detallada y específica para el siguiente paso.", "expected_output": "Descripción de lo que se espera obtener."}}
            // ... hasta N pasos
          ],
          "prerequisites": ["Si el paso 2 requiere la salida del paso 1, menciónalo aquí."]
        }}
        
        META DEL USUARIO: "{user_query}"
        CONTEXTO ADICIONAL (si existe): {context if context else "Ninguno"}
        
        Genera el JSON completo siguiendo el formato estricto requerido.
        """
        
        # Aquí se llamaría a la API LLM con el prompt_template
        print(f"--- Enviando prompt de planificación al modelo de IA... ---")
        
        # **SIMULACIÓN DE RESPUESTA DE LLM**
        # En un entorno real, aquí obtendrías el JSON del modelo.
        simulated_response = {
            "plan_title": "Plan de Proyecto Detallado",
            "steps": [
                {"step_number": 1, "action": "web_agent: Buscar las 5 últimas tendencias en IA generativa para el sector X.", "expected_output": "Una lista concisa de 5 tendencias con enlaces."},
                {"step_number": 2, "action": "summarization_agent: Sintetizar las 5 tendencias encontradas y compararlas en términos de madurez tecnológica.", "expected_output": "Un análisis comparativo y matizado de las tendencias."}
            ],
            "prerequisites": ["Ninguno"]
        }

        return {"plan": simulated_response}