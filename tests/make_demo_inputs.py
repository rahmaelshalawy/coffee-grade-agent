# Creates a broken file and a non-bean image, to show the agent handling bad inputs
from pathlib import Path
from PIL import Image

from config import INPUT_DIR

INPUT_DIR.mkdir(exist_ok=True)
(INPUT_DIR / "broken.jpg").write_text("this is not a real image")
Image.new("RGB", (224, 224), (128, 128, 128)).save(INPUT_DIR / "not_a_bean.png")
print("Demo inputs created in", INPUT_DIR)
