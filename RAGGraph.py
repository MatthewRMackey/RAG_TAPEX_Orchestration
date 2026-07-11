from typing import TypedDict, List
from langgraph.graph import StateGraph, END, START
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Define State schema
class RAGState(TypedDict):
    query: str
    documents: List[Document]
    context: str
    answer: str

# class to scope the retriever without redefinition on retriever_node calls
class RAGGraph:
    def __init__(self, retriever, llm, system_msg=None):
        self.retriever = retriever
        self.llm = llm
        self.system_msg = system_msg or "You are a Q/A expert. Answer \
        the QUESTION in less than 50 words using the provided CONTEXT."
        self.graph = self.build_graph()

    # build retriever node
    def retriever_node(self, state: RAGState):
        docs = self.retriever.invoke(state['query'])
        return {"documents":docs}

    def summarizer_node(self, state: RAGState):
        # prepare context
        docs = state["documents"]
        context = "\n\n".join([doc.page_content for doc in docs])

        # build prompts
        messages = [SystemMessage(content=self.system_msg),
                    HumanMessage(content=f"QUESTION: {state['query']}\n\nCONTEXT: {context}")]


        # Generate response with LLM
        answer = self.llm.invoke(messages)

        return {"context":context,
                "answer":answer.content}

    # assigns nodes and edges in graph
    # compiles the graph
    def build_graph(self):
        # orchistration workflow
        workflow = StateGraph(RAGState)

        # add nodes
        workflow.add_node("retrieve", self.retriever_node)
        workflow.add_node("summarizer", self.summarizer_node)

        # add edges
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "summarizer")
        workflow.add_edge("summarizer", END)

        # compile workflow
        return workflow.compile()

    # call graph
    def invoke(self, initial_state):
        return self.graph.invoke(initial_state)