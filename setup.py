#!/usr/bin/env python3
"""
Script de configuración automática para el chatbot con Qwen2.5
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Ejecuta un comando y maneja errores"""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"{description} completado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error en {description}:")
        print(f"Salida: {e.stdout}")
        print(f"Error: {e.stderr}")
        return False

def main():
    print("Configurando chatbot con Qwen2.5...")
    
    # 1. Instalar dependencias Python
    if not run_command("pip install -r requirements.txt", 
                      "Instalando dependencias Python"):
        print("Error instalando dependencias. Verifica que Python y pip estén instalados.")
        return False
    
    # 2. Verificar instalación de Ollama
    print("\nInstrucciones para Ollama:")
    print("1. Descarga Ollama desde: https://ollama.ai/download")
    print("2. Instálalo y asegúrate que esté en PATH")
    print("3. Ejecuta: ollama pull qwen2.5:7b-instruct")
    print("4. O si tienes más VRAM: ollama pull qwen2.5:14b-instruct")
    
    # Verificar si Ollama está disponible
    if run_command("ollama --version", "Verificando Ollama"):
        print("Ollama detectado correctamente")
        
        # Preguntar qué modelo descargar
        print("\n¿Qué modelo prefieres?")
        print("1. Qwen2.5 7B (recomendado, ~4-5GB VRAM)")
        print("2. Qwen2.5 14B (mejor calidad, ~8-9GB VRAM)")
        
        choice = input("\nElige (1 o 2): ").strip()
        
        if choice == "1":
            model = "qwen2.5:7b-instruct"
        elif choice == "2":
            model = "qwen2.5:14b-instruct"
        else:
            model = "qwen2.5:7b-instruct"
            print("Usando modelo por defecto: 7B")
        
        print(f"\nDescargando {model}...")
        print("Esto puede tomar varios minutos...")
        
        if run_command(f"ollama pull {model}", f"Descargando {model}"):
            print(f"Modelo {model} listo para usar")
        else:
            print("Error descargando modelo. Intenta manualmente:")
            print(f"ollama pull {model}")
    else:
        print("Ollama no detectado. Instálalo desde https://ollama.ai/download")
    
    print("\nConfiguración completada!")
    print("Ejecuta 'python chatbot.py' para iniciar el chatbot")

if __name__ == "__main__":
    main()