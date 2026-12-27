"""מצייר את שלבי ה-Workflow לקובץ workflow_diagram.html.

python scripts/draw_workflow.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.utils.workflow import draw_all_possible_flows

from rag_agent.settings import settings
from rag_agent.workflow import ProjectWorkflow

if __name__ == "__main__":
    draw_all_possible_flows(ProjectWorkflow(), filename=str(settings.diagram_path))
    print(f"Saved {settings.diagram_path}")
