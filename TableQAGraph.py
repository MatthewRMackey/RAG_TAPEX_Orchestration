from typing import TypedDict, List
from langgraph.graph import StateGraph, END, START
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

class TableQAState(TypedDict):
    query: str
    csv_path: str
    answer: str

# Defining a similar modular graph as the RAGGraph
# The table_qa_node expects the model to implement invoke
# with question and directory to a csv.
class TableQAGraph:
    def __init__(self, csv_finder, table_qa_model):
        self.csv_finder = csv_finder
        self.table_qa_model = table_qa_model
        self.graph = self.build_graph()

    # Determine which csv contains the relevant data
    # Placeholder for more robust solution when expanding later
    def csv_finder_node(self, state):
        return {'csv_path':"./csvs/companies.csv"}

    # Call tableQA model (MS-TAPEX)
    def table_qa_node(self, state):
        answer = self.table_qa_model.invoke(
            question = state['query'],
            table_path = state['csv_path']
        )

        return {"answer" : answer}

    # Cefine nodes and edges in orchestration workflow
    def build_graph(self):
        # workflows
        workflow = StateGraph(TableQAState)
        workflow.add_node("find_csv", self.csv_finder_node)
        workflow.add_node("tqa", self.table_qa_node)

        # edges
        workflow.add_edge(START, "find_csv")
        workflow.add_edge("find_csv", "tqa")
        workflow.add_edge("tqa", END)

        # compile
        return workflow.compile()

    def invoke(self, initial_state):
        return self.graph.invoke(initial_state)