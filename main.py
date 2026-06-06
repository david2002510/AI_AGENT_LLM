"""
Punto de entrada del asistente.
Modo CLI interactivo con historial de conversación.
"""

import logging
import sys
from pathlib import Path
import yaml

from src.core.llm_client import OllamaClient
from src.core.memory import AssistantMemory
from src.agents.orchestrator import Orchestrator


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


def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    
    print("\n🤖 Local AI Assistant — Multi-Agent System")
    print("=" * 50)
    print("Inicializando... (puede tardar unos segundos)\n")
    
    # Inicializar componentes core
    llm = OllamaClient()
    memory = AssistantMemory(llm)
    orchestrator = Orchestrator(llm, memory)
    
    print("✅ Sistema listo. Escribe 'exit' para salir.\n")
    
    conversation_history = []
    
    while True:
        try:
            user_input = input("Tú: ").strip()
            
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "salir"):
                print("👋 Hasta luego!")
                break
            
            print("\n🔄 Procesando...\n")
            
            result = orchestrator.run(
                task=user_input,
                context={"history": conversation_history},
            )
            
            response = result["result"]
            print(f"Asistente: {response}\n")
            
            # Actualizar historial para contexto multi-turn
            conversation_history.append(
                {"role": "user", "content": user_input}
            )
            conversation_history.append(
                {"role": "assistant", "content": response}
            )
            
            # Mantener solo los últimos 10 turnos para no saturar contexto
            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]
            
            # Mostrar qué agentes se usaron (modo debug)
            if result.get("metadata"):
                agents_used = result["metadata"].get("agents_used", [])
                print(f"  [Agentes usados: {', '.join(agents_used)}]\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Saliendo...")
            break
        except ConnectionError as e:
            print(f"\n❌ Error de conexión: {e}\n")
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            print(f"\n⚠️  Error: {e}\n")
    
    llm.close()


if __name__ == "__main__":
    main()