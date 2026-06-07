from typing import Dict, Any, List, Optional
import datetime

class TaskGraph:
    """
    Gestiona el estado completo de una tarea de procesamiento de información.
    """
    def __init__(self, initial_input: str):
        self.initial_input = initial_input
        self.current_step: str = "START"
        self.state_history: List[Dict[str, Any]] = []
        self.context_data: Dict[str, Any] = {
            "original_query": initial_input,
            "intermediate_results": {},
            "final_output": None
        }
        self.error_occurred: bool = False
        self.error_message: Optional[str] = None

    def update_state(self, step_name: str, result: Any, context_updates: Optional[Dict[str, Any]] = None):
        """
        Actualiza el estado con un nuevo paso y sus resultados.
        """
        self.state_history.append({
            "step": step_name,
            "result": result,
            "timestamp": datetime.datetime.now().isoformat()
        })
        self.current_step = step_name

        if context_updates:
            self.context_data.update(context_updates)
            
        # Actualizar resultados intermedios específicos
        if result is not None and isinstance(result, dict):
             self.context_data["intermediate_results"].update(result)

    def record_error(self, error_message: str):
        """
        Registra un error y detiene el proceso.
        """
        self.error_occurred = True
        self.error_message = error_message
        self.current_step = "FAILED"
        self.state_history.append({"step": "ERROR", "result": str(error_message)})

    def get_summary(self) -> Dict[str, Any]:
        """
        Devuelve un resumen legible del estado actual.
        """
        return {
            "initial_query": self.initial_input,
            "current_step": self.current_step,
            "final_output": self.context_data["final_output"],
            "intermediate_results": self.context_data["intermediate_results"],
            "error": self.error_message
        }