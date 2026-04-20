# 🤖 Agentic AI Course Assistant

**Author:** Akshat (Roll: 2329007)  
**Course:** Agentic AI Hands-On Course (Dr. Kanthi Kiran Sirra)

## 📌 Project Overview
The Agentic AI Course Assistant is a production-grade AI agent designed to help B.Tech students navigate the 13-day Agentic AI course. Instead of just answering questions, this agent autonomously plans its execution path, retrieves course-specific documents, manages conversational memory, utilizes external tools, and grades its own answers to prevent hallucinations.

## 🚀 Core Features
* **ChromaDB RAG:** A custom vector knowledge base containing all 13 days of course concepts.
* **LangGraph Orchestration:** A multi-node state graph separating routing logic from business logic.
* **Conversation Memory:** Context persistence within active sessions using `MemorySaver`.
* **Self-Reflection (Eval Node):** An automated evaluation loop that checks answer faithfulness (threshold > 0.7) before displaying it to the user.
* **Tool Usage:** A real-time datetime tool for calculating days remaining until capstone and test deadlines.
* **Adversarial Defense:** Built-in safeguards against prompt injections, false premises, and out-of-scope questions.

## 🛠️ Tech Stack
* **Framework:** LangGraph, LangChain
* **LLM:** Llama-3.3-70b-versatile (via Groq)
* **Vector DB & Embeddings:** ChromaDB, SentenceTransformers (`all-MiniLM-L6-v2`)
* **Frontend:** Streamlit

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Akshatsingh07/Agentic-ai-capstone.git](https://github.com/YOUR_USERNAME/Agentic-ai-capstone.git)
   cd Agentic-ai-capstone

2. **Install dependencies:**
    pip install -r requirements.txt
    (Note: requires streamlit, chromadb, sentence-transformers, langchain-groq, langgraph, python-dotenv)

3. **Set up Environment Variables:**
    Create a .env file in the root directory and add your Groq API key:
    GROQ_API_KEY=your_api_key_here

4. **Launch the app:**
    ```bash
    streamlit run capstone_streamlit.py
