import ast
import json
from pathlib import Path


def test_colab_notebook_is_valid_json_and_code_cells_parse():
    notebook_path = Path("notebooks/Amazon_Review_Sentiment_Analysis.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"]
    parsed_code_cells = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        # Colab's %pip magic is the only notebook-specific command in code cells.
        source = "\n".join(
            line for line in source.splitlines()
            if not line.lstrip().startswith(("%", "!",))
        )
        if source.strip():
            ast.parse(source, filename=f"notebook-cell-{index}")
            parsed_code_cells += 1
    assert parsed_code_cells >= 5
