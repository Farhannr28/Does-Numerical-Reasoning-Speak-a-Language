"""Configure the current Python kernel for the numerical comparison notebooks in Colab."""
import os
from pathlib import Path
import subprocess
import sys

from google.colab import userdata

root = Path("/content/Does-Numerical-Reasoning-Speak-a-Language")
if not root.exists():
    subprocess.run(["git", "clone",
                    "https://github.com/Farhannr28/Does-Numerical-Reasoning-Speak-a-Language.git",
                    str(root)], check=True)
requirements = root / "requirements.txt"
if not requirements.is_file():
    raise FileNotFoundError(f"Missing project requirements in {root}")
if not os.environ.get("HF_TOKEN"):
    try:
        token = userdata.get("HF_TOKEN")
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        token = None
    if token:
        os.environ["HF_TOKEN"] = token

pip = [sys.executable, "-m", "pip"]
subprocess.run([*pip, "uninstall", "-y", "torchvision"], check=True)
subprocess.run([*pip, "install", "-r", str(requirements)], check=True)
os.chdir(root)
