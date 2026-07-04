import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# Nuevas importaciones modernas (LCEL) que no usan 'langchain.chains'
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Cargar la API Key
load_dotenv()

def formatear_documentos(docs):
    """Función auxiliar para unir el texto de los PDFs encontrados"""
    return "\n\n".join(doc.page_content for doc in docs)

def iniciar_sistema_rag():
    print("Iniciando sistema RAG de la UPAO (Arquitectura LCEL)...")
    
    # 2. Ingesta de Datos
    loader = PyPDFDirectoryLoader("documentos")
    documentos = loader.load()
    
    if not documentos:
        print("Error: No se encontraron PDFs en la carpeta 'documentos'.")
        return None

    # 3. Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    fragmentos = text_splitter.split_documents(documentos)

    # 4. Embeddings y Vector Store (FAISS)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_documents(fragmentos, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 5. Configurar el LLM (Gemini Pro)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)

    # 6. Definir el Prompt
    prompt = ChatPromptTemplate.from_template("""
    Eres un asistente académico experto de la Universidad Privada Antenor Orrego (UPAO). 
    Tu objetivo es responder a las consultas de los estudiantes utilizando ÚNICAMENTE 
    los siguientes fragmentos de contexto recuperados de los reglamentos oficiales.

    Contexto recuperado:
    {context}

    Pregunta del usuario: {pregunta}

    Instrucciones:
    - Si la respuesta no está en el contexto, di claramente: 'Lo siento, no encuentro esta información en los documentos de la universidad.'
    - Sé claro, estructurado y profesional.
    """)

    # 7. Cadena LCEL (El nuevo estándar, reemplaza a create_retrieval_chain)
    rag_chain = (
        {"context": retriever | formatear_documentos, "pregunta": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

# ================= EJECUCIÓN =================
if __name__ == "__main__":
    sistema = iniciar_sistema_rag()
    
    if sistema:
        print("\n¡Sistema listo! Escribe 'salir' para terminar.")
        while True:
            consulta = input("\nPregunta para el repositorio UPAO: ")
            if consulta.lower() == 'salir':
                break
            
            # Ejecutamos la cadena con LCEL
            respuesta = sistema.invoke(consulta)
            
            print("\n--- RESPUESTA ---")
            print(respuesta)
            print("-----------------\n")