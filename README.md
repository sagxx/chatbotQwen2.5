# Chatbot con Qwen2.5 y Sistema RAG

Un chatbot conversacional inteligente que utiliza el modelo Qwen2.5 ejecutándose localmente y puede responder preguntas sobre documentos específicos usando tecnología RAG (Retrieval Augmented Generation).

## ¿Qué hace este chatbot?

Este sistema combina un modelo de lenguaje avanzado con un sistema de recuperación de documentos para ofrecer:

- **Conversaciones inteligentes**: Responde preguntas de manera natural usando Qwen2.5
- **Consultas sobre documentos**: Analiza archivos PDF y TXT para responder preguntas específicas
- **Interfaz web intuitiva**: Acceso fácil desde el navegador con subida de archivos
- **Procesamiento local**: Todo funciona en la computadora local, sin enviar datos a internet
- **Memoria contextual**: Recuerda la conversación mientras está activo

## Requisitos del Sistema

### Hardware Mínimo
- **GPU**: RTX 3060 Ti o superior (8GB VRAM mínimo)
- **RAM**: 16GB mínimo (32GB recomendado)
- **Almacenamiento**: 10GB libres para modelos y dependencias
- **CPU**: Procesador de 4 núcleos o superior

### Software
- **Sistema Operativo**: Windows 10/11, Linux Ubuntu 20.04+, macOS 10.15+
- **Python**: Versión 3.8 a 3.12 (3.11 recomendado)
- **Git**: Para clonar el repositorio

# Manual de Instalación

## Paso 1: Preparar el Sistema

### 1.1 Clonar el Repositorio
```bash
git clone [URL_DEL_REPOSITORIO]
cd chatbot_v01
```

### 1.2 Verificar Python
Comprobar que Python esté instalado correctamente:
```bash
python --version
pip --version
```

**Si Python no está instalado o presenta errores:**
1. Descargar Python 3.11 desde: https://www.python.org/downloads/
2. Durante la instalación, **marcar obligatoriamente "Add Python to PATH"**
3. Reiniciar la terminal después de la instalación
4. Verificar nuevamente con `python --version`

## Paso 2: Instalar Dependencias

### 2.1 Instalar Librerías Python
```bash
pip install -r requirements.txt
```

**Librerías que se instalarán:**
- gradio (interfaz web)
- langchain (procesamiento de documentos)
- chromadb (base de datos vectorial)
- sentence-transformers (embeddings)
- ollama (cliente para modelo local)
- torch, transformers (machine learning)

### 2.2 Verificar Instalación
```bash
python -c "import gradio, langchain, chromadb; print('Dependencias instaladas correctamente')"
```

## Paso 3: Configurar Ollama

### 3.1 Instalar Ollama
1. Descargar desde: https://ollama.ai/download
2. Instalar siguiendo las instrucciones del sistema operativo
3. Verificar instalación:
```bash
ollama --version
```

### 3.2 Descargar Modelo Qwen2.5
**Opción A - Modelo Ligero (Recomendado):**
```bash
ollama pull qwen2.5:7b-instruct
```
- Tamaño: ~4.7 GB
- VRAM requerida: 6-8 GB
- Velocidad: Rápida

**Opción B - Modelo Avanzado:**
```bash
ollama pull qwen2.5:14b-instruct
```
- Tamaño: ~8.2 GB
- VRAM requerida: 10-12 GB
- Calidad: Superior

### 3.3 Verificar Modelos Disponibles
```bash
ollama list
```

## Paso 4: Ejecutar el Sistema

### 4.1 Iniciar el Chatbot
```bash
python chatbot.py
```

**El sistema se ejecutará en:** http://localhost:7860

### 4.2 Agregar Documentos al Sistema

**Método A: Carpeta de Documentos**
1. Colocar archivos .txt o .pdf en la carpeta `data/`
2. El sistema cargará automáticamente todos los documentos al iniciar
3. Reiniciar el chatbot para procesar nuevos archivos

**Método B: Subida a través de la Interfaz Web**
1. Acceder a la interfaz en http://localhost:7860
2. Utilizar el panel "Subir Documentos" en la parte derecha
3. Seleccionar archivos .txt o .pdf
4. El sistema procesará el archivo inmediatamente

### 4.3 Realizar Consultas

**Ejemplos de preguntas efectivas:**
- "¿Cuáles son los servicios principales mencionados en el documento?"
- "¿Qué información hay sobre precios de productos?"
- "¿Cuáles son los horarios de trabajo establecidos?"
- "Explica el proceso de [tema específico del documento]"

**Tipos de consultas soportadas:**
- Búsqueda de información específica
- Resúmenes de contenido
- Comparaciones entre datos
- Explicaciones de procesos o conceptos

# Estructura del Proyecto

```
chatbot_v01/
├── chatbot.py          # Aplicación principal del chatbot
├── rag_system.py       # Sistema de recuperación de documentos (RAG)
├── setup.py           # Script de configuración automática
├── requirements.txt   # Lista de dependencias Python
├── data/             # Carpeta para almacenar documentos
│   ├── ejemplo_empresa.txt    # (Archivo de ejemplo)
│   └── productos.txt          # (Archivo de ejemplo)
├── chroma_db/        # Base de datos vectorial (se crea automáticamente)
└── README.md         # Manual de instalación y uso
```

# Configuración Avanzada

## Cambiar Modelo de Lenguaje

Para utilizar un modelo diferente, modificar el archivo `chatbot.py`:

```python
# Línea 175 aproximadamente
chatbot = QwenChatbot(model_name="qwen2.5:14b-instruct")  # Modelo más potente
```

**Modelos disponibles:**
- `qwen2.5:7b-instruct` - Modelo estándar (recomendado)
- `qwen2.5:14b-instruct` - Modelo avanzado (requiere más VRAM)
- `qwen2.5:32b-instruct` - Modelo profesional (requiere hardware potente)

## Ajustar Parámetros del Sistema RAG

Modificar el archivo `rag_system.py` para personalizar el comportamiento:

```python
# Líneas 38-42: Configuración de división de texto
self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,        # Tamaño de fragmentos (por defecto: 1000)
    chunk_overlap=300,      # Superposición entre fragmentos (por defecto: 200)
    length_function=len,
)

# Línea 159: Número de documentos relevantes por consulta
relevant_docs = self.search_similar_documents(query, n_results=5)  # Por defecto: 3
```

## Configurar Puerto de la Aplicación

Modificar el archivo `chatbot.py` para cambiar el puerto web:

```python
# Línea 259-264: Configuración del servidor
demo.launch(
    server_name="0.0.0.0",
    server_port=8080,       # Cambiar puerto (por defecto: 7860)
    share=False,
    debug=False
)
```

# Solución de Problemas

## Error: Python no Reconocido
```bash
# Si aparece "no se reconoce 'python' como comando"
# 1. Reinstalar Python desde python.org
# 2. Marcar obligatoriamente "Add Python to PATH"
# 3. Reiniciar completamente la terminal

# Verificar instalación correcta
python --version
pip --version
```

## Error: Ollama no Disponible
```bash
# Verificar instalación de Ollama
ollama --version

# Si no está instalado, descargar desde: https://ollama.ai/download

# Listar modelos disponibles
ollama list

# Si no hay modelos, descargar:
ollama pull qwen2.5:7b-instruct
```

## Error: Memoria Insuficiente
**Síntomas:** El chatbot se cuelga o responde muy lento

**Soluciones:**
1. Utilizar el modelo 7B en lugar del 14B
2. Cerrar aplicaciones que consuman GPU (juegos, software de edición)
3. Verificar VRAM disponible con `nvidia-smi` (si se usa NVIDIA)
4. Reiniciar el sistema para liberar memoria

## Error: Documentos no se Procesan
**Verificaciones:**
1. Comprobar que los archivos estén en formato UTF-8
2. Asegurar que los PDFs no tengan protección por contraseña
3. Revisar los mensajes de error en la consola del chatbot
4. Verificar que los archivos no estén corruptos

## Restablecer Sistema RAG
Para limpiar completamente la base de datos de documentos:

**Windows:**
```cmd
# 1. Detener el chatbot (Ctrl + C)
# 2. Eliminar base de datos de embeddings
rmdir /s chroma_db
# 3. Opcional: limpiar documentos de ejemplo
del data\*.txt data\*.pdf
# 4. Reiniciar chatbot
python chatbot.py
```

**Linux/macOS:**
```bash
# 1. Detener el chatbot (Ctrl + C)
# 2. Eliminar base de datos de embeddings
rm -rf chroma_db
# 3. Opcional: limpiar documentos de ejemplo
rm data/*.txt data/*.pdf
# 4. Reiniciar chatbot
python chatbot.py
```

# Gestión de Documentos

## Agregar Documentos Propios

### Formatos Soportados
- **Archivos de texto**: .txt (UTF-8)
- **Documentos PDF**: .pdf (sin protección por contraseña)
- **Próximamente**: .docx, .md

### Proceso de Incorporación
1. **Copiar archivos a la carpeta data:**
   ```bash
   cp "documento.pdf" data/
   cp "archivo.txt" data/
   ```

2. **Reiniciar el chatbot para procesarlos:**
   ```bash
   python chatbot.py
   ```

3. **Verificar incorporación:**
   - El sistema mostrará en consola: "Procesando X documentos..."
   - En la interfaz web, el contador de documentos se actualizará

## Eliminar Documentos de Ejemplo

El proyecto incluye documentos de ejemplo que pueden eliminarse:

**Windows:**
```cmd
del data\ejemplo_empresa.txt
del data\productos.txt
```

**Linux/macOS:**
```bash
rm data/ejemplo_empresa.txt
rm data/productos.txt
```

**Luego reiniciar el chatbot para aplicar cambios.**

# Información Técnica

## Tecnologías Utilizadas
- **Modelo de Lenguaje**: Qwen2.5 (7B/14B parámetros)
- **Framework RAG**: LangChain
- **Base de Datos Vectorial**: ChromaDB
- **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
- **Interfaz Web**: Gradio
- **Servidor de Modelos**: Ollama

## Arquitectura del Sistema
1. **Carga de Documentos**: Conversión a chunks de texto
2. **Generación de Embeddings**: Vectorización de contenido
3. **Almacenamiento**: Base de datos vectorial ChromaDB
4. **Consulta**: Búsqueda por similitud semántica
5. **Generación**: Respuesta contextualizada con Qwen2.5

## Rendimiento Esperado
- **Tiempo de carga inicial**: 30-60 segundos
- **Procesamiento de documentos**: ~1 segundo por página
- **Tiempo de respuesta**: 2-10 segundos (dependiendo del hardware)
- **Documentos simultáneos**: Sin límite teórico

---

**Versión**: 1.0
**Última actualización**: 2024
**Compatibilidad**: Windows 10+, Linux Ubuntu 20.04+, macOS 10.15+