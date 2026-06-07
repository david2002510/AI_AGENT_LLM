from typing import List, Dict, Any

# Importamos dependencias simuladas basadas en el contexto
from ..core.llm_client import LLMClient
# Se asume que LLMClient existe y tiene async methods

class ValidatorAgent:
    """
    Agente responsable de validar si los resultados obtenidos (de la ejecución de tareas)
    satisfacen completamente el objetivo original planteado por el usuario. Detecta inconsistencias 
    o información faltante comparando resultados con un objetivo maestro.

    Este agente depende de la funcionalidad asíncrona de LLMClient.
    """
    def __init__(self, llm_client: LLMClient, objective: str):
        """
        Inicializa el validador inyectando la dependencia del cliente LLM.

        Args:
            llm_client: Instancia del cliente LLM (ej. OllamaClient) que expone métodos asíncronos.
            objective: La cadena de texto que define el objetivo que debe ser validado.
        """
        self.llm_client = llm_client
        self.objective = objective

    async def execute(self, execution_results: List[Dict[str, Any]]) -> str:
        """
        Compara el objetivo inicial con los resultados obtenidos para determinar la calidad y completitud.

        Args:
            execution_results: Una lista de diccionarios, donde cada diccionario debe
                                 contener 'agent' (nombre del agente) y 'result' (resultado).
                                 Ejemplo: [{'agent': 'AgentA', 'result': 'Datos X'}, ...]
        
        Returns:
            Un string detallado con el estado de la validación y el reporte del LLM.
        """
        print(f"--- ValidatorAgent: Iniciando validación contra el objetivo: {self.objective[:50]}...")

        # 1. Preparar el prompt de validación
        contexto_resultados = "\n---\n".join([
            f"Agente: {res['agent']} | Resultado: {res.get('result', 'Sin resultado')}"
            for res in execution_results
        ])
        
        # Leer el prompt desde el archivo y usarlo
        try:
            system_message_template = await self.llm_client.read_file_content(
                filepath="prompts/validator.txt"
            )
        except Exception as e:
            # Si falla la lectura del archivo, usamos un fallback o lanzamos un error más informativo
            system_message_template = f"ERROR: No se pudo leer el prompt de validación. Usando un mensaje de sistema genérico. {e}"

        # El prompt final combina la lectura del archivo (que es el cuerpo principal)
        # con la estructura de entrada (contexto_resultados).
        prompt = f"""
        ============================================
        OBJETIVO ORIGINAL DEL USUARIO: "{self.objective}"
        ============================================

        ============================================
        RESULTADOS OBTENIDOS DE LA EJECUCIÓN:
        ============================================
        {contexto_resultados}

        Por favor, realiza tu análisis completando las tres secciones requeridas según las instrucciones del sistema.
        """

        try:
            # 2. Llamar al LLM usando el método de texto plano y asíncrono
            # Se usa 'general' como modelo predeterminado para tareas de razonamiento complejo.
            analysis = await self.llm_client.generate_text(
                prompt=prompt,
                model_key="general",
                system_message=system_message_template
            )
            
            return f"Validación Exitosa. Reporte de Validación Obtenido:\n{analysis}"

        except Exception as e:
            return f"Error al ejecutar la validación con el LLM. Asegúrate de que el cliente LLM esté inicializado correctamente y Ollama esté corriendo. Error: {e}"
