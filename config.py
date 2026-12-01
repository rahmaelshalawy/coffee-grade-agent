from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "USK-Coffee"     # train / val / test folders go here
MODEL_PATH = ROOT / "coffee_model.pt"
INPUT_DIR = ROOT / "new_beans"              # images the agent should grade
OUTPUT_DIR = ROOT / "output"                # agent results go here

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 3e-4
THRESHOLD = 0.80                            # agent confidence needed to decide on its own

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
