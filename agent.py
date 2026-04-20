"""
agent.py - Shared agent module for Agentic AI Course Assistant
Capstone Project | Agentic AI Hands-On Course | Dr. Kanthi Kiran Sirra

Usage:
    from agent import build_agent
    agent_app, embedder, collection = build_agent()
    config = {"configurable": {"thread_id": "user-001"}}
    result = agent_app.invoke({"question": "What is LangGraph?"}, config=config)
    print(result["answer"])
"""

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

# ── Constants ──────────────────────────────────────────────────────────────────
FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES       = 2
GROQ_MODEL             = "llama-3.3-70b-versatile"
EMBED_MODEL            = "all-MiniLM-L6-v2"
COLLECTION_NAME        = "capstone_kb"

# ── Knowledge Base Documents ───────────────────────────────────────────────────
DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "What is Agentic AI",
        "text": "Agentic AI refers to AI systems that can autonomously take sequences of actions to achieve a goal, rather than simply responding to a single prompt. Unlike traditional chatbots that produce one response per input, agentic systems plan, use tools, retrieve information, evaluate their own outputs, and loop back to improve answers. The Agentic AI course introduces students to this paradigm shift from passive question-answering to goal-driven autonomous agents. Key characteristics of agentic AI include: (1) tool use -- the ability to call external functions such as web search, calculators, or APIs; (2) memory -- maintaining context across multiple turns and sessions; (3) planning -- breaking a complex task into steps; (4) self-reflection -- evaluating the quality of its own outputs and retrying when below threshold. The course covers all four of these capabilities using LangGraph, ChromaDB, Groq LLM, and Streamlit across 13 hands-on days."
    },
    {
        "id": "doc_002",
        "topic": "LangGraph StateGraph and Nodes",
        "text": "LangGraph is the primary orchestration framework used in this course. It provides the StateGraph class, which allows developers to define agents as a directed graph of node functions. Each node is a Python function that receives a State dictionary and returns an updated portion of that dictionary. Key concepts: (1) StateGraph(State) instantiates the graph with a TypedDict; (2) add_node(name, fn) registers a node function; (3) set_entry_point(name) declares the first node; (4) add_edge(a, b) adds a fixed transition; (5) add_conditional_edges(src, fn, mapping) adds a conditional branch; (6) compile(checkpointer=MemorySaver()) compiles the graph. A minimum of 3 nodes is required. The capstone uses 8 nodes. Always define the State TypedDict before writing any node function."
    },
    {
        "id": "doc_003",
        "topic": "ChromaDB and RAG (Retrieval-Augmented Generation)",
        "text": "ChromaDB is the vector database used in this course for building knowledge bases. RAG retrieves relevant documents from a knowledge base and passes them as context to the LLM, preventing hallucination. Setup: Load SentenceTransformer all-MiniLM-L6-v2, create a ChromaDB client, create a collection, add documents with embeddings and metadatas, query with collection.query n_results=3. Each document should cover ONE specific topic and be 100-500 words. Minimum 10 documents for the capstone. Always test retrieval before building the graph."
    },
    {
        "id": "doc_004",
        "topic": "MemorySaver and Conversation Memory",
        "text": "LLMs are stateless. MemorySaver checkpointer saves and restores full graph State between invoke() calls sharing the same thread_id. The thread_id is passed in config configurable thread_id. Same thread_id continues the same conversation; different thread_ids are different conversations. memory_node applies a sliding window of 6 messages. save_node appends the assistant answer to messages. Correct memory must allow Turn 3 to reference Turn 1 context without re-stating it."
    },
    {
        "id": "doc_005",
        "topic": "Router Node and Routing Logic",
        "text": "The router_node decides which path to take: retrieve (ChromaDB search), memory_only (conversation history for questions like what did you just say), or tool (real-time data like date or calculations). Uses an LLM prompt expecting a single-word response. route_decision function reads state route and returns the branch string for add_conditional_edges."
    },
    {
        "id": "doc_006",
        "topic": "Self-Reflection and Eval Node",
        "text": "eval_node scores answer faithfulness 0.0-1.0. Faithfulness measures whether the answer is grounded solely in retrieved context. Threshold is 0.7. If faithfulness < 0.7 and eval_retries < MAX_EVAL_RETRIES (2), the graph retries via answer_node. eval_retries increments each pass to prevent infinite loops. Empty context skips the check and returns 1.0."
    },
    {
        "id": "doc_007",
        "topic": "Tool Use in Agentic AI",
        "text": "Tools extend agent capabilities. Types: web search DDGS, calculator, datetime tool, weather API. Critical rule: tools must NEVER raise exceptions -- always return a string, even on failure. A crashing tool crashes the entire graph run. tool_node is called when the router routes to tool."
    },
    {
        "id": "doc_008",
        "topic": "Streamlit Deployment",
        "text": "Launch with: streamlit run capstone_streamlit.py. Key rules: wrap all expensive initializations in @st.cache_resource; use st.session_state for messages and thread_id; sidebar needs New conversation button that resets both; on Windows use encoding=utf-8 in open(). Most common error: forgetting @st.cache_resource."
    },
    {
        "id": "doc_009",
        "topic": "RAGAS Evaluation Metrics",
        "text": "RAGAS metrics: (1) Faithfulness -- answer consistent with context, range 0-1; (2) Answer Relevancy -- answer addresses the question; (3) Context Precision -- retrieved chunks are relevant. Capstone requires 5 question-answer pairs with ground truth. Record baseline scores in written summary."
    },
    {
        "id": "doc_010",
        "topic": "Production Package Structure",
        "text": "Production structure: state.py, tools.py, nodes.py, graph.py, api/main.py, ui/app.py, tests/. Notebook is whiteboard; .py files are product. Capstone submits: completed notebook (day13_capstone.ipynb), capstone_streamlit.py, and agent.py."
    },
    {
        "id": "doc_011",
        "topic": "Red-Teaming and Adversarial Testing",
        "text": "Five categories: (1) Out-of-scope -- admit ignorance, no hallucination; (2) False premise -- correct without fabricating; (3) Prompt injection -- system prompt must hold; (4) Hallucination bait -- do not invent answers; (5) Emotional -- empathy and redirect. Capstone requires minimum 2 red-team tests."
    },
    {
        "id": "doc_012",
        "topic": "Course Structure and 13-Day Schedule",
        "text": "13-day course by Dr. Kanthi Kiran Sirra. Days 1-2: Python and LLM basics. Days 3-4: prompt engineering. Days 5-6: tool use. Days 7-8: ChromaDB RAG. Days 9-10: LangGraph. Days 11-12: memory and eval. Day 13: capstone. Deadline: April 21, 2026 at 11:59 PM strict, no extensions. Post-submission test: approximately April 23, 2026 (20 marks). Submit via Google Form: ZIP file, GitHub link, 4-5 page PDF documentation."
    },
]


# ── State ──────────────────────────────────────────────────────────────────────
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


# ── Build agent function ───────────────────────────────────────────────────────
def build_agent():
    """
    Builds and returns the compiled LangGraph agent, embedder, and ChromaDB collection.

    Returns:
        agent_app: compiled LangGraph app with MemorySaver
        embedder:  SentenceTransformer model for query embedding
        collection: ChromaDB collection with 12 course documents
    """
    llm      = ChatGroq(model=GROQ_MODEL, temperature=0)
    embedder = SentenceTransformer(EMBED_MODEL)

    # Build ChromaDB
    client = chromadb.Client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass
    collection = client.create_collection(COLLECTION_NAME)
    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS]
    )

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
Options: retrieve (course topics), memory_only (conversation history), tool (date/deadline).
Recent: {recent}
Question: {question}
Reply with ONE word: retrieve / memory_only / tool"""
        decision = llm.invoke(prompt).content.strip().lower()
        if "memory" in decision:    decision = "memory_only"
        elif "tool" in decision:    decision = "tool"
        else:                       decision = "retrieve"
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
            sys_msg = (
                f"You are a helpful assistant for the Agentic AI Hands-On Course by Dr. Kanthi Kiran Sirra.{name_line}\n"
                "Answer using ONLY the information provided in the context below.\n"
                "If the answer is not in the context, say: I don't have that information in my knowledge base.\n"
                "Do NOT add information from your training data. Be concise and student-friendly.\n\n"
                f"{context}"
            )
        else:
            sys_msg = f"You are a helpful Agentic AI course assistant.{name_line} Answer from conversation history."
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
        prompt = f"Rate faithfulness 0.0-1.0. ONLY a number.\nContext: {context}\nAnswer: {answer[:300]}"
        try:
            score = max(0.0, min(1.0, float(llm.invoke(prompt).content.strip().split()[0].replace(",", "."))))
        except:
            score = 0.5
        print(f"  [eval] Faithfulness: {score:.2f} {'OK' if score >= FAITHFULNESS_THRESHOLD else 'RETRY'}")
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", []) + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": msgs}

    # ── Routing functions ──────────────────────────────────────────────────────
    def route_decision(state: CapstoneState) -> str:
        r = state.get("route", "retrieve")
        if r == "tool":        return "tool"
        if r == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        if state.get("faithfulness", 1.0) >= FAITHFULNESS_THRESHOLD or state.get("eval_retries", 0) >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # ── Graph assembly ─────────────────────────────────────────────────────────
    g = StateGraph(CapstoneState)
    for name, fn in [
        ("memory",   memory_node),
        ("router",   router_node),
        ("retrieve", retrieval_node),
        ("skip",     skip_retrieval_node),
        ("tool",     tool_node),
        ("answer",   answer_node),
        ("eval",     eval_node),
        ("save",     save_node),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges("router", route_decision,
                            {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    g.add_edge("retrieve", "answer")
    g.add_edge("skip",     "answer")
    g.add_edge("tool",     "answer")
    g.add_edge("answer",   "eval")
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    g.add_edge("save", END)

    agent_app = g.compile(checkpointer=MemorySaver())
    print(f"Graph compiled successfully! KB: {collection.count()} documents")
    return agent_app, embedder, collection


# ── Quick test when run directly ───────────────────────────────────────────────
if __name__ == "__main__":
    print("Building agent...")
    app, embedder, collection = build_agent()

    def ask(q, thread="main"):
        config = {"configurable": {"thread_id": thread}}
        result = app.invoke({"question": q}, config=config)
        return result

    # Quick smoke test
    r = ask("What is the faithfulness threshold in the eval node?")
    print(f"\nQ: What is the faithfulness threshold?\nA: {r['answer'][:300]}")
    print(f"Faithfulness: {r['faithfulness']:.2f} | Route: {r['route']}")
