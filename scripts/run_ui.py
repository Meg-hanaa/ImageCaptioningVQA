# Runner script to launch the Gradio UI

import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.user_interface_module.app import demo


if __name__ == "__main__":
    demo.launch()

