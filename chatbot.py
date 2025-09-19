"""
Chatbot conversacional con Qwen2.5 y sistema RAG
"""

import gradio as gr
import requests
import json
from typing import List, Tuple, Optional
from rag_system import initialize_rag_system, RAGSystem

class QwenChatbot:
    def __init__(self, 
                 model_name: str = "qwen2.5:7b-instruct",
                 ollama_url: str = "http://localhost:11434"):
        
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.rag_system = None
        
        # Verificar conexión con Ollama
        self.check_ollama_connection()
        
        # Inicializar sistema RAG
        self.initialize_rag()
    
    def check_ollama_connection(self):
        """Verifica que Ollama esté ejecutándose"""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                
                if self.model_name in model_names:
                    print(f"Modelo {self.model_name} disponible")
                else:
                    print(f"Modelo {self.model_name} no encontrado")
                    print(f"Modelos disponibles: {model_names}")
                    if model_names:
                        self.model_name = model_names[0]
                        print(f"Usando modelo: {self.model_name}")
            else:
                print("Error conectando con Ollama")
        except Exception as e:
            print(f"Ollama no está ejecutándose: {str(e)}")
            print("Inicia Ollama antes de usar el chatbot")
    
    def initialize_rag(self):
        """Inicializa el sistema RAG"""
        try:
            self.rag_system = initialize_rag_system()
            stats = self.rag_system.get_collection_stats()
            print(f"Sistema RAG inicializado: {stats['total_documents']} documentos")
        except Exception as e:
            print(f"Error inicializando RAG: {str(e)}")
            self.rag_system = None
    
    def generate_response(self, prompt: str, context: str = "") -> str:
        """Genera respuesta usando Ollama"""
        try:
            # Construir prompt con contexto si está disponible
            if context:
                full_prompt = f"""Contexto relevante:
{context}

Pregunta del usuario: {prompt}

Por favor responde basándote en el contexto proporcionado. Si el contexto no contiene información relevante, indícalo claramente."""
            else:
                full_prompt = prompt
            
            # Llamada a Ollama
            payload = {
                "model": self.model_name,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 2048
                }
            }
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', 'Error: No se recibió respuesta')
            else:
                return f"Error del servidor: {response.status_code}"
                
        except Exception as e:
            return f"Error generando respuesta: {str(e)}"
    
    def chat_with_rag(self, message: str, history: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], str]:
        """Función principal de chat con RAG"""
        # Buscar contexto relevante si RAG está disponible
        context = ""
        if self.rag_system:
            try:
                context = self.rag_system.get_context_for_query(message)
                if context:
                    print(f"Contexto encontrado: {len(context)} caracteres")
            except Exception as e:
                print(f"Error buscando contexto: {str(e)}")
        
        # Generar respuesta
        response = self.generate_response(message, context)
        
        # Actualizar historial
        history.append((message, response))
        
        return history, ""
    
    def upload_and_process_file(self, file_path: str) -> str:
        """Procesa archivo subido al sistema RAG"""
        if not self.rag_system:
            return "Sistema RAG no disponible"
        
        try:
            # Determinar tipo de archivo
            if file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                documents = self.rag_system.load_text_directly(
                    content, 
                    {"source": file_path, "type": "uploaded_file"}
                )
            elif file_path.endswith('.pdf'):
                from langchain.document_loaders import PyPDFLoader
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            else:
                return "Tipo de archivo no soportado"
            
            # Procesar y almacenar
            self.rag_system.process_and_store_documents(documents)
            
            stats = self.rag_system.get_collection_stats()
            return f"Archivo procesado correctamente. Total documentos: {stats['total_documents']}"
            
        except Exception as e:
            return f"Error procesando archivo: {str(e)}"
    
    def get_system_status(self) -> str:
        """Obtiene estado del sistema"""
        status = []
        
        # Estado de Ollama
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                status.append(f"Ollama: Conectado")
                status.append(f"Modelo: {self.model_name}")
            else:
                status.append("Ollama: Error de conexión")
        except:
            status.append("Ollama: No disponible")
        
        # Estado de RAG
        if self.rag_system:
            stats = self.rag_system.get_collection_stats()
            status.append(f"RAG: {stats['total_documents']} documentos")
        else:
            status.append("RAG: No disponible")
        
        return "\n".join(status)

def create_gradio_interface():
    """Crea la interfaz de Gradio"""
    chatbot = QwenChatbot()
    
    with gr.Blocks(title="Chatbot con Qwen2.5") as demo:
        gr.Markdown("# Chatbot con Qwen2.5 y RAG")
        gr.Markdown("Chatbot conversacional que puede responder preguntas sobre tus documentos")
        
        with gr.Row():
            with gr.Column(scale=3):
                chatbot_interface = gr.Chatbot(
                    label="Conversación",
                    height=500
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        label="Escribe tu mensaje",
                        placeholder="Haz una pregunta...",
                        scale=4
                    )
                    send_btn = gr.Button("Enviar", scale=1)
                
                clear_btn = gr.Button("Limpiar conversación")
            
            with gr.Column(scale=1):
                gr.Markdown("### Panel de Control")
                
                status_display = gr.Textbox(
                    label="Estado del Sistema",
                    value=chatbot.get_system_status(),
                    interactive=False,
                    lines=5
                )
                
                refresh_status_btn = gr.Button("Actualizar Estado")
                
                gr.Markdown("### Subir Documentos")
                file_upload = gr.File(
                    label="Subir archivo (.txt, .pdf)",
                    file_types=[".txt", ".pdf"]
                )
                
                upload_status = gr.Textbox(
                    label="Estado de subida",
                    interactive=False
                )
        
        # Eventos
        msg.submit(
            chatbot.chat_with_rag,
            inputs=[msg, chatbot_interface],
            outputs=[chatbot_interface, msg]
        )
        
        send_btn.click(
            chatbot.chat_with_rag,
            inputs=[msg, chatbot_interface],
            outputs=[chatbot_interface, msg]
        )
        
        clear_btn.click(
            lambda: ([], ""),
            outputs=[chatbot_interface, msg]
        )
        
        file_upload.upload(
            chatbot.upload_and_process_file,
            inputs=[file_upload],
            outputs=[upload_status]
        )
        
        refresh_status_btn.click(
            chatbot.get_system_status,
            outputs=[status_display]
        )
    
    return demo

if __name__ == "__main__":
    print("Iniciando chatbot con Qwen2.5...")
    
    # Crear interfaz
    demo = create_gradio_interface()
    
    # Lanzar aplicación
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=False
    )