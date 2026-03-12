from config import init_llamaindex_settings
init_llamaindex_settings()

from workflow_rag import ProjectWorkflow
from llama_index.utils.workflow import draw_all_possible_flows


def main():
    print("Drawing workflow diagram...")

    workflow = ProjectWorkflow(timeout=300, verbose=False)

    draw_all_possible_flows(
        workflow,
        filename="workflow_diagram.html",
    )

    print("Workflow diagram saved to workflow_diagram.html")


if __name__ == "__main__":
    main()