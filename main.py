"""
Punto de entrada del asistente.
Modo CLI interactivo con historial de conversación.
"""

import logging
import sys
from pathlib import Path
import yaml
import gradio as gr

from src.core.llm_client import OllamaClient
from src.core.memory import AssistantMemory
from src.agents.orchestrator import Orchestrator


# Inicialización de componentes fuera de la función principal para que sean reutilizables
# Esto se ejecutará al importar el módulo
logger = logging.getLogger(__name__)
llm = OllamaClient()
memory = AssistantMemory(llm)
orchestrator = Orchestrator(llm, memory)
    

def setup_logging():
    config = yaml.safe_load(Path("config/system.yaml").read_text())
    log_cfg = config["system"]
    
    Path("logs").mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_cfg["log_level"]),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_cfg["log_file"]),
            logging.StreamHandler(sys.stdout),
        ],
    )
            

def chat_interface(message: str, history: list[list[str]]):
    """
    Función de backend para Gradio.
    Procesa el mensaje del usuario usando el orquestador de agentes.

    Args:
        message: El mensaje de texto enviado por el usuario.
        history: El historial de la conversación en formato de Gradio ([user_msg, assistant_msg], ...).

    Returns:
        Una lista de mensajes de Gradio, incluyendo el mensaje del asistente.
    """
    logger.info(f"Received message: {message}")

    # 1. Reconstruir el historial de forma compatible con el procesamiento interno (lista de diccionarios)
    # Gradio history: [[u1, a1], [u2, a2], ...]
    # Nuestro sistema necesita: [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}, ...]

    conversation_history = []
    for user_msg, assistant_msg in history:
        conversation_history.append({"role": "user", "content": user_msg})
        conversation_history.append({"role": "assistant", "content": assistant_msg})

    # Añadir el mensaje actual del usuario
    conversation_history.append({"role": "user", "content": message})

    try:
        # Ejecutar la orquestación
        result = orchestrator.invoke(
            task=message,
            context={"history": conversation_history},
            )

        response = result["result"]
        metadata = result.get("metadata", {})

        # Formatear la respuesta para Gradio
        response_output = f"Asistente: {response}\n  [Agentes usados: {', '.join(metadata.get('agents_used', []))}]."

        # Devolver el nuevo mensaje del asistente.
        # Gradio espera el mensaje actual para agregarlo al historial.
        return response_output, history + [[message, response_output]]
    except Exception as e:
        logger.error(f"Error during orchestration: {e}", exc_info=True)
        error_msg = f"⚠️ Error interno al procesar la solicitud: {e}"
        return error_msg, history + [[message, error_msg]]


def main():
    setup_logging()

    # --- Adaptación a Gradio ---
    print("\n🤖 Local AI Assistant — Multi-Agent System (Gradio UI)")
    print("=" * 50)
    print("Inicializando Gradio UI...")

    # Definir la interfaz de Gradio
    # Usamos 'ChatInterface' que maneja el estado del historial automáticamente
    # Nota: Aunque el 'ChatInterface' se usa, debemos pasar nuestra lógica de 'backend' personalizada
    # que maneja el contexto avanzado (como los metadatos de los agentes).

    # Para usar nuestra función custom chat_interface, usaremos gr.Blocks para mayor control.
    with gr.Blocks() as demo:
        gr.Markdown("# 🤖 Local AI Assistant Multi-Agent System")
        gr.Markdown("Este asistente utiliza orquestación de agentes para resolver tareas complejas.")

        # Crear un componente de chatbox (usando Chatbot para el historial)
        chatbot_history = gr.Chatbot(label="Conversación")

        msg = gr.Textbox(label="Tu Pregunta")
        with gr.Row():
            submit_btn = gr.Button("Enviar")

        # Configurar la lógica de interacción
        # Cuando se hace clic en Enviar o se presiona Enter:
        submit_btn.click(
            fn=chat_interface,
            inputs=[msg, chatbot_history],
            outputs=[chatbot_history, msg] # Devolvemos el resultado al chatbot y limpiamos el input
        )
        # Permitir enviar con Enter
        msg.submit(
            fn=chat_interface,
            inputs=[msg, chatbot_history],
            outputs=[chatbot_history, msg]
        )

    # Iniciar la aplicación de Gradio
    demo.queue()
    demo.launch()
if __name__ == "__main__":
    # Llamamos a main(), que ahora lanza Gradio
    main()

# Los siguientes componentes fueron movidos fuera de main() o adaptados:
# llm, memory, orchestrator se inicializan globalmente.

