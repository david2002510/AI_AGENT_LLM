# src/agents/summarizer_agent.py

from base_agent import BaseAgent
import json
from typing import List, Dict

class SummarizerAgent(BaseAgent):
    """
    Agente encargado de la síntesis de información.
    Recibe resultados de múltiples fuentes (Web, Planificación, etc.) y los condensa
    en un informe coherente, eliminando redundancias y presentando conclusiones finales.
    """
    def __init__(self):
        super().__init__("summarization_agent", "Sintetizador de Resultados")

    def execute(self, original_goal: str, raw_inputs: List[dict], context: dict = None) -> dict:
        """
        Sintetiza múltiples fuentes de datos proporcionadas.
        :param original_goal: El objetivo inicial del usuario.
        :param raw_inputs: Lista de resultados de otros agentes o fuentes.
        :param context: Contexto adicional.
        :return: Un resumen final estructurado.
        """
        print("\n--- Ejecutando SummarizerAgent: Sintetizando información ---")
        print(f"Objetivo original: {original_goal}")
        print(f"Fuentes a procesar: {len(raw_inputs)} resultados.")
        
        # Construcción del prompt que incluye todos los resultados
        input_summary = "\n---\n".join([
            f"[{i+1}] Tipo: {res.get('agent_used', 'N/A')}, Resultado: {str(res.get('output', 'Sin contenido'))}"
            for i, res in enumerate(raw_inputs)
        ])

        prompt_template = f"""
        Eres un redactor ejecutivo y analista principal. Tu única tarea es tomar los resultados fragmentados a continuación y crear un informe final coherente y profesional.
        
        1. **Análisis**: Identifica los puntos clave y las conclusiones principales de TODAS las fuentes.
        2. **Coherencia**: Redacta un texto fluido que integre la información, eliminando repeticiones.
        3. **Estructura**: El informe debe tener las siguientes secciones: 
           A. Resumen Ejecutivo (Máximo 3 puntos).
           B. Hallazgos Clave (Detalles soportados por las fuentes).
           C. Conclusión/Recomendación (Respuesta directa y lista de acciones recomendadas).
           
        --- INICIO DE RESULTADOS ---
        {input_summary}
        --- FIN DE RESULTADOS ---
        
        Objetivo inicial del usuario: "{original_goal}"
        
        Genera el informe final estrictamente siguiendo las secciones A, B y C.
        """
        
        # Aquí se llamaría a la API LLM con el prompt_template
        print(f"--- Enviando prompt de síntesis al modelo de IA... ---")
        
        # **SIMULACIÓN DE RESPUESTA DE LLM**
        simulated_summary = {
            "executive_summary": "Se concluye que el Sector X está madurando rápidamente, con un enfoque creciente en la IA predictiva. El plan debe centrarse en la comparación de tecnologías, priorizando la implementación escalonada.",
            "key_findings": "Los hallazgos indican tres áreas críticas: tendencia A (Alta madurez), tendencia B (Intermedia, requiere validación) y tendencia C (Experimental, alto riesgo/alta recompensa).",
            "recommendations": ["1. Iniciar un piloto con la tecnología B. 2. Crear un informe de viabilidad para la tecnología C. 3. Usar el plan paso a paso para guiar la ejecución."]
        }
        
        return {"final_report": simulated_summary}