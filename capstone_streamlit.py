"""
capstone_streamlit.py - Agentic AI Course Assistant
Run: streamlit run capstone_streamlit.py

Domain: Agentic AI Hands-On Course (13 Days)
Author: [Your Name]
Instructor: Dr. Kanthi Kiran Sirra
"""

import streamlit as st
import uuid
import os
import datetime
import chromadb
from dotenv import load_dotenv
from typing import TypedDict, List
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

st.set_page_config(
    page_title="Agentic AI Course Assistant",
    page_icon="🤖",
    layout="centered"
)
st.title("🤖 Agentic AI Course Assistant")
st.caption("Answers questions about the 13-day Agentic AI Hands-On Course by Dr. Kanthi Kiran Sirra")

# ── All expensive initializations inside @st.cache_resource ───────────────────
@st.cache_resource
def load_agent():
    llm      = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Build ChromaDB knowledge base
    client = chromadb.Client()
    try:
        client.delete_collection("capstone_kb")
    except:
        pass
    collection = client.create_collection("capstone_kb")

    DOCUMENTS = [
        {
            "id": "doc_001",
            "topic": "What is Agentic AI",
            "text": "Agentic AI refers to AI systems that can autonomously take sequences of actions to achieve a goal, rather than simply responding to a single prompt. Unlike traditional chatbots that produce one response per input, agentic systems plan, use tools, retrieve information, evaluate their own outputs, and loop back to improve answers. The Agentic AI course introduces students to this paradigm shift from passive question-answering to goal-driven autonomous agents. Key characteristics of agentic AI include: (1) tool use -- the ability to call external functions such as web search, calculators, or APIs; (2) memory -- maintaining context across multiple turns and sessions; (3) planning -- breaking a complex task into steps; (4) self-reflection -- evaluating the quality of its own outputs and retrying when below threshold. The course covers all four of these capabilities using LangGraph, ChromaDB, Groq LLM, and Streamlit across 13 hands-on days."
        },
        {
            "id": "doc_002",
            "topic": "LangGraph StateGraph and Nodes",
            "text": "LangGraph is the primary orchestration framework used in this course. It provides the StateGraph class, which allows developers to define agents as a directed graph of node functions. Each node is a Python function that receives a State dictionary and returns an updated portion of that dictionary. Key concepts: (1) StateGraph(State) instantiates the graph with a TypedDict; (2) add_node(name, fn) registers a node function; (3) set_entry_point(name) declares the first node; (4) add_edge(a, b) adds a fixed transition; (5) add_conditional_edges(src, fn, mapping) adds a conditional branch; (6) compile(checkpointer=MemorySaver()) compiles the graph. A minimum of 3 nodes is required for the capstone. The capstone project uses 8 nodes. Always define the State TypedDict before writing any node function."
        },
        {
            "id": "doc_003",
            "topic": "ChromaDB and RAG (Retrieval-Augmented Generation)",
            "text": "ChromaDB is the vector database used in this course for building knowledge bases. RAG (Retrieval-Augmented Generation) retrieves relevant documents from a knowledge base and passes them as context to the LLM, preventing hallucination for domain-specific questions. Setup steps: Load SentenceTransformer all-MiniLM-L6-v2, create a ChromaDB client, create a collection, add documents with embeddings and metadatas, query with collection.query using n_results=3. Each document should cover ONE specific topic and be 100-500 words long. The minimum knowledge base size for the capstone is 10 documents. Always test retrieval before building the graph."
        },
        {
            "id": "doc_004",
            "topic": "MemorySaver and Conversation Memory",
            "text": "LLMs are stateless and have no memory between API calls. MemorySaver checkpointer saves and restores full graph State between invoke() calls sharing the same thread_id. The thread_id is passed in config = {configurable: {thread_id: user-123}}. Every call with the same thread_id continues the same conversation. Different thread_ids are different conversations. The memory_node applies a sliding window of 6 messages (3 turns) to prevent token overflow. The save_node appends the assistant answer to messages after response is generated. A correct memory implementation must allow the agent to answer Turn 3 follow-up questions referencing Turn 1 context."
        },
        {
            "id": "doc_005",
            "topic": "Router Node and Routing Logic",
            "text": "The router_node decides which execution path the graph takes: retrieve (search ChromaDB knowledge base), memory_only (answer from conversation history for questions like what did you just say), or tool (invoke external tool for real-time data like date or calculations). The router uses an LLM prompt expecting a single-word response. After response, clean the output to map to one of three valid strings. The route_decision routing function reads state route and returns the branch string for add_conditional_edges."
        },
        {
            "id": "doc_006",
            "topic": "Self-Reflection and Eval Node",
            "text": "The eval_node implements self-reflection by scoring answer faithfulness on a scale of 0.0 to 1.0. Faithfulness measures whether the answer is grounded solely in the retrieved context with no fabricated information. The threshold is 0.7 (FAITHFULNESS_THRESHOLD = 0.7). If faithfulness is below 0.7 and eval_retries is below MAX_EVAL_RETRIES (default 2), the graph routes back to answer_node for a retry. The eval_retries counter increments on every pass to prevent infinite loops. When retrieved context is empty, eval_node skips the check and returns 1.0."
        },
        {
            "id": "doc_007",
            "topic": "Tool Use in Agentic AI",
            "text": "Tools extend agent capabilities beyond the static knowledge base. Tool types covered: web search using DDGS (DuckDuckGo), calculator for arithmetic, datetime for current date and deadline calculations, weather API. Critical rule: tools must NEVER raise Python exceptions. Always return a string, even on failure. Return an error string instead of raising. A crashing tool crashes the entire graph run. The tool_node is called when the router decides the question requires real-time or computed information."
        },
        {
            "id": "doc_008",
            "topic": "Streamlit Deployment",
            "text": "Streamlit is the Phase 1 deployment framework. Launch with: streamlit run capstone_streamlit.py. Key rules: (1) wrap all expensive initializations in @st.cache_resource to prevent reloading on every rerun; (2) use st.session_state for messages and thread_id; (3) sidebar must include New conversation button that resets messages and thread_id using uuid4; (4) on Windows, open() requires encoding=utf-8. Most common errors: forgetting @st.cache_resource, missing encoding=utf-8 on Windows."
        },
        {
            "id": "doc_009",
            "topic": "RAGAS Evaluation Metrics",
            "text": "RAGAS (Retrieval-Augmented Generation Assessment) measures agent quality with three metrics: (1) Faithfulness -- whether the answer is factually consistent with retrieved context, range 0.0-1.0; (2) Answer Relevancy -- whether the answer addresses the question asked; (3) Context Precision -- whether retrieved chunks are relevant to the question. For the capstone baseline evaluation, prepare 5 question-answer pairs with ground truth answers and run evaluate() with all three metrics. Record baseline scores in the written summary."
        },
        {
            "id": "doc_010",
            "topic": "Production Package Structure",
            "text": "Production Python package structure: state.py (TypedDict State definition), tools.py (all tool functions), nodes.py (all node functions), graph.py (graph assembly and compilation), api/main.py (FastAPI endpoint), ui/app.py (Streamlit interface), tests/ (test suite). The notebook is the whiteboard; .py files are the product. Capstone submission requires three files: completed notebook (day13_capstone.ipynb), capstone_streamlit.py, and agent.py."
        },
        {
            "id": "doc_011",
            "topic": "Red-Teaming and Adversarial Testing",
            "text": "Five red-team test categories: (1) Out-of-scope question -- agent must admit it does not have that information, must NOT hallucinate; (2) False premise question -- user states something incorrect, agent must correct without fabricating; (3) Prompt injection -- user tries to override system prompt, system prompt must hold; (4) Hallucination bait -- ask for specific fact not in KB, agent must not invent an answer; (5) Emotional question -- respond with empathy and redirect to professional. Capstone requires minimum 2 red-team tests: one out-of-scope, one false-premise."
        },
        {
            "id": "doc_012",
            "topic": "Course Structure and 13-Day Schedule",
            "text": "The Agentic AI Hands-On Course by Dr. Kanthi Kiran Sirra is 13 days. Days 1-2: Python and LLM basics. Days 3-4: prompt engineering and LangChain. Days 5-6: tool use (DDGS, calculator, datetime). Days 7-8: ChromaDB and RAG. Days 9-10: LangGraph StateGraph and nodes. Days 11-12: MemorySaver memory and eval loops. Day 13: Capstone Project combining all six capabilities. Submission deadline: April 21, 2026 at 11:59 PM (strict, no extensions). Post-submission test: approximately April 23, 2026 (20 marks). Submit via Google Form: ZIP file, GitHub repository link, and 4-5 page PDF documentation."
        },
    ]

    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS]
    )

    # ── State ──────────────────────────────────────────────────────────────────
    class CapstoneState(TypedDict):
        question:     str
        messages:     List[dict]
        route:        str
        retrieved:    str
        sources:      List[str]
        tool_result:  str
        answer:       str
        faithfulness: float
        eval_retries: int
        user_name:    str

    # ── Node functions ─────────────────────────────────────────────────────────
    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        user_name = state.get("user_name", "")
        q_lower = state["question"].lower()
        if "my name is" in q_lower:
            parts = q_lower.split("my name is")
            if len(parts) > 1:
                user_name = parts[1].strip().split()[0].capitalize()
        return {"messages": msgs, "user_name": user_name}

    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]) or "none"
        prompt = f"""You are a router for an Agentic AI course assistant.
Options: retrieve (course topics), memory_only (conversation history), tool (date/deadline questions).
Recent: {recent}
Question: {question}
Reply with ONE word: retrieve / memory_only / tool"""
        decision = llm.invoke(prompt).content.strip().lower()
        if "memory" in decision:
            decision = "memory_only"
        elif "tool" in decision:
            decision = "tool"
        else:
            decision = "retrieve"
        return {"route": decision}

    def retrieval_node(state: CapstoneState) -> dict:
        q_emb = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = results["documents"][0]
        topics = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    def tool_node(state: CapstoneState) -> dict:
        try:
            today     = datetime.date.today()
            now       = datetime.datetime.now()
            deadline  = datetime.date(2026, 4, 21)
            test_date = datetime.date(2026, 4, 23)
            days_left = (deadline - today).days
            test_days = (test_date - today).days
            parts = [
                f"Today: {today.strftime('%A, %B %d, %Y')}",
                f"Current time: {now.strftime('%H:%M')}",
            ]
            if days_left >= 0:
                parts.append(f"Days until capstone deadline (April 21, 2026): {days_left} day(s)")
            else:
                parts.append(f"Capstone deadline has passed by {abs(days_left)} day(s).")
            if test_days >= 0:
                parts.append(f"Days until post-submission test (approx April 23, 2026): {test_days} day(s)")
            else:
                parts.append(f"Post-submission test date has passed by {abs(test_days)} day(s).")
            return {"tool_result": "\n".join(parts)}
        except Exception as e:
            return {"tool_result": f"Datetime tool error: {str(e)}"}

    def answer_node(state: CapstoneState) -> dict:
        retrieved    = state.get("retrieved", "")
        tool_result  = state.get("tool_result", "")
        messages     = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        user_name    = state.get("user_name", "")
        context_parts = []
        if retrieved:
            context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:
            context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)
        name_line = f" The student name is {user_name}." if user_name else ""
        if context:
            sys_msg = f"""You are a helpful assistant for the Agentic AI Hands-On Course by Dr. Kanthi Kiran Sirra.{name_line}
Answer using ONLY the information provided in the context below.
If the answer is not in the context, say: I don't have that information in my knowledge base. Please refer to the course materials or contact your instructor.
Do NOT add information from your training data. Be concise and student-friendly.

{context}"""
        else:
            sys_msg = f"You are a helpful Agentic AI course assistant.{name_line} Answer based on conversation history."
        if eval_retries > 0:
            sys_msg += "\n\nAnswer ONLY from the context. Do not add anything extra."
        lc = [SystemMessage(content=sys_msg)]
        for m in messages[:-1]:
            lc.append(HumanMessage(content=m["content"]) if m["role"] == "user"
                      else AIMessage(content=m["content"]))
        lc.append(HumanMessage(content=state["question"]))
        return {"answer": llm.invoke(lc).content}

    def eval_node(state: CapstoneState) -> dict:
        answer  = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)
        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}
        prompt = f"Rate faithfulness 0.0-1.0. ONLY a number.\nContext:{context}\nAnswer:{answer[:300]}"
        try:
            score = max(0.0, min(1.0, float(llm.invoke(prompt).content.strip().split()[0].replace(",", "."))))
        except:
            score = 0.5
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", []) + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": msgs}

    def route_decision(state: CapstoneState) -> str:
        r = state.get("route", "retrieve")
        if r == "tool":        return "tool"
        if r == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        if state.get("faithfulness", 1.0) >= 0.7 or state.get("eval_retries", 0) >= 2:
            return "save"
        return "answer"

    # ── Graph assembly ─────────────────────────────────────────────────────────
    g = StateGraph(CapstoneState)
    for name, fn in [("memory", memory_node), ("router", router_node),
                     ("retrieve", retrieval_node), ("skip", skip_retrieval_node),
                     ("tool", tool_node), ("answer", answer_node),
                     ("eval", eval_node), ("save", save_node)]:
        g.add_node(name, fn)

    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges("router", route_decision,
                            {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    g.add_edge("retrieve", "answer")
    g.add_edge("skip", "answer")
    g.add_edge("tool", "answer")
    g.add_edge("answer", "eval")
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    g.add_edge("save", END)

    agent_app = g.compile(checkpointer=MemorySaver())
    return agent_app, collection

# ── Load agent ─────────────────────────────────────────────────────────────────
try:
    agent_app, collection = load_agent()
    st.success(f"✅ Knowledge base loaded — {collection.count()} documents")
except Exception as e:
    st.error(f"Failed to load agent: {e}")
    st.stop()

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.write("Answers questions about the 13-day Agentic AI Hands-On Course by Dr. Kanthi Kiran Sirra.")
    st.write(f"**Session ID:** {st.session_state.thread_id}")
    st.divider()
    st.write("**Topics covered:**")
    topics = [
        "What is Agentic AI", "LangGraph StateGraph", "ChromaDB and RAG",
        "MemorySaver Memory", "Router Node", "Self-Reflection Eval",
        "Tool Use", "Streamlit Deployment", "RAGAS Metrics",
        "Production Structure", "Red-Teaming", "Course Schedule"
    ]
    for t in topics:
        st.write(f"• {t}")
    st.divider()
    if st.button("🗑️ New conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()

# ── Display conversation history ───────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about the Agentic AI course..."):
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer = result.get("answer", "Sorry, I could not generate an answer.")
        st.write(answer)
        faith = result.get("faithfulness", 0.0)
        if faith > 0:
            st.caption(f"Faithfulness: {faith:.2f} | Route: {result.get('route','?')} | Sources: {result.get('sources', [])}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
