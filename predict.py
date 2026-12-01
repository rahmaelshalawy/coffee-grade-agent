# Give it one photo, get a quality decision
import sys
from pathlib import Path

from agent import CoffeeGradeAgent

QUALITY = {
    "premium": "Grade 1 - Premium",
    "longberry": "Grade 2 - Longberry",
    "peaberry": "Grade 2 - Peaberry",
    "defect": "Rejected - Defect",
    "needs_review": "Uncertain - needs human review",
}

def main():
    if len(sys.argv) < 2:
        print("Usage: py predict.py path\\to\\photo.jpg")
        return

    path = Path(sys.argv[1])
    if not path.is_file():
        print("File not found:", path)
        return

    agent = CoffeeGradeAgent()
    try:
        img = agent.perceive(path)
    except Exception as e:
        print("Could not open this file as an image:", e)
        return

    label, conf, strategy = agent.decide(img)
    print()
    print("Photo:     ", path.name)
    print("Quality:   ", QUALITY.get(label, label))
    print("Confidence:", f"{conf:.1%}")
    print("Decision:  ", strategy)
    print()

if __name__ == "__main__":
    main()