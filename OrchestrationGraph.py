from RAGGraph import RAGGraph
from typing import TypedDict, List
from langgraph.graph import StateGraph, END, START
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from TableQAGraph import TableQAGraph

class OrchestratorState(TypedDict):
    # Routing properties
    query: str
    rag_answer: str
    tqa_answer: str
    final_answer: str
    # RAGState properties
    rag_query: str
    documents: List[Document]
    context: str
    # TableQAState properties
    tqa_query: str
    csv_path: str

class OrchestratorGraph:
    def __init__(self, retriever, llm, csv_finder, table_qa_model):
        self.rag_graph = RAGGraph(retriever, llm)
        self.table_qa_graph = TableQAGraph(None, table_qa_model)
        self.llm = llm
        self.graph = self.build_graph()

    # Use the llm to decompose the prompt into QA (RAG) and tableQA (TAPEX)
    # and route components to subgraph agents.
    def router_node(self, state):

        # Build the role and the query messages
        sys_message = "You are a task decomposition expert. You only goal is to decompose the prompt into \
        a general Question/Answer and table Q/A components. Consider summaries, synthesis, and overviews \
        to be indicative of a general Q/A component, and dates, metrics, an quantities to be indicative \
        of a table Q/A component. It's possible that the prompt has both or neither Q/A types. The \
        corresponding response should always be 'None' for a component that is not present. You should be \
        conservative on assuming both question types. There will be a single component associated with each \
        sentence. Always output the components in the form: QA: <qa component>\nTQA: <tqa component>."
        query_message = f"Segment that QA tasks: {state['query']}"

        messages = [
            SystemMessage(content=sys_message),
            HumanMessage(content=query_message)
        ]

        # decomposed prompts
        response = self.llm.invoke(messages)
        route = response.content.strip().lower().split("\n")

        # separate components here
        rag_query = route[0][3:].strip()
        tqa_query = route[1][4:].strip()

        if route == "none" and route == "none":
            return {"rag_answer":"Decomposition failure.",
                    "tqa_answer":"Decomposition failure."}

        return {"rag_query": rag_query,
                "tqa_query": tqa_query}

    # invokes the RAGGraph
    def ragqa_subgraph_node(self, state):

        # router didn't find RAG prompt component
        if state['rag_query'] == 'none':
            return {"rag_answer": 'none'}

        result = self.rag_graph.invoke({'query':state['rag_query']})

        return {"rag_answer": result["answer"],
                "documents": result['documents'],
                "context": result['context']}

    # invokes the tableqa subgraph
    def tableqa_subgraph_node(self, state):
        # router didn't find RAG prompt component
        if state['tqa_query'] == 'none':
            return {"tqa_answer": 'none'}

        result = self.table_qa_graph.invoke({'query':state['tqa_query']})

        return {"tqa_answer": result["answer"],
                "csv_path": result["csv_path"]}

    # fuses the subgraph branches into a final output
    def fusion_node(self, state):

        # build system message and prompt
        sys_message = "You are a question/answer synthesis expert. You will be given a prompt and it's \
        two questions along with their corresponding answers. Your goal is to provide a synthesized answer \
        to the prompt using the two component answers. If one component contains 'none', simply ignore \
        it in your answer and only address the questions that have respective answers."
        query_message = f"Prompt: {state['query']}\nQ1: {state['rag_query']}\nQ2: {state['tqa_query']}\
        \nA1: {state['rag_answer']}\nA2:{state['tqa_answer']}"

        messages = [
            SystemMessage(content=sys_message),
            HumanMessage(content=query_message)
        ]

        # get fused answer
        response = self.llm.invoke(messages)

        return {"final_answer":response.content.strip()}


    # define the nodes and edges
    def build_graph(self):
        workflow = StateGraph(OrchestratorState)

        # nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("rag_qa", self.ragqa_subgraph_node)
        workflow.add_node("table_qa", self.tableqa_subgraph_node)
        workflow.add_node("fusion", self.fusion_node)

        # edges
        workflow.add_edge(START, "router")

        # edge from task sementer to parallel paths
        workflow.add_edge("router", "rag_qa")
        workflow.add_edge("router", "table_qa")

        # merge through fusion node
        workflow.add_edge("rag_qa", "fusion")
        workflow.add_edge("table_qa", "fusion")
        workflow.add_edge("fusion", END)

        # compile
        return workflow.compile()

    def invoke(self, initial_state):
        return self.graph.invoke(initial_state)