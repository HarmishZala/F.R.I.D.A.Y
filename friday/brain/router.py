import asyncio
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from friday.config import config


class ConversationState(TypedDict):
    messages: Annotated[list, add_messages]
    response: str


class LLMRouter:
    """LangGraph-based conversation agent using ChatGroq."""

    def __init__(self):
        self._llm: ChatGroq | None = None
        self._graph = None
        self._system_prompt = (
            f"You are {config.assistant_name}, a helpful personal AI assistant. "
            "You are speaking to your user via voice, so keep responses concise, "
            "natural, and conversational. Avoid markdown, bullet points, or long lists — "
            "respond as you would in a spoken conversation."
        )
        self._history: list = []

    def _build_graph(self):
        """Build the LangGraph conversation graph."""

        llm = self._llm

        def chat(state: ConversationState) -> ConversationState:
            messages = [SystemMessage(content=self._system_prompt)] + state["messages"]
            response = llm.invoke(messages)
            return {"messages": [response], "response": response.content}

        graph = StateGraph(ConversationState)
        graph.add_node("chat", chat)
        graph.add_edge(START, "chat")
        graph.add_edge("chat", END)

        return graph.compile()

    def load(self):
        """Initialize LLM and compile the graph."""
        self._llm = ChatGroq(
            api_key=config.groq_api_key,
            model=config.cloud_model,
            temperature=1,
            max_tokens=1024,
        )
        self._graph = self._build_graph()
        print(f"[LLM] LangGraph agent ready (Groq: {config.cloud_model})")

    def query(self, user_text: str) -> str:
        """Send a message through the LangGraph agent."""
        if self._graph is None:
            raise RuntimeError("LLM not loaded. Call load() first.")

        self._history.append(HumanMessage(content=user_text))

        try:
            result = self._graph.invoke({"messages": self._history, "response": ""})
            response = result["response"]
            self._history.append(AIMessage(content=response))

            # Trim history
            if len(self._history) > 40:
                self._history = self._history[-40:]

            return response
        except Exception as e:
            print(f"[LLM] Error: {e}")
            return "I'm having trouble processing that right now."

    async def query_async(self, user_text: str) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.query, user_text)

    def clear_history(self):
        self._history.clear()
