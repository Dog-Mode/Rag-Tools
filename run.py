"""Run from source without an editable install: python run.py process ..."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cadastro_rag.cli import main

if __name__ == "__main__":
    main()
