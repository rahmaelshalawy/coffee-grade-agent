# Step 3 of the project: the Agent. Perceive -> Decide -> Act -> Evaluate, with no human input
import json
import shutil
from pathlib import Path

import torch
from PIL import Image

from config import INPUT_DIR, OUTPUT_DIR, THRESHOLD
from data_utils import get_transforms
from model import load_model


class CoffeeGradeAgent:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.classes = load_model(self.device)
        self.test_tf, self.flip_h, self.flip_v = get_transforms()[1:]
        self.stats = {"total": 0, "direct": 0, "tta": 0, "review": 0, "failed": 0}
        self.log = []

    # 1. Perceive: read the image from the environment
    def perceive(self, path):
        return Image.open(path).convert("RGB")

    @torch.no_grad()
    def probs_for(self, img, transforms_list):
        outs = []
        for tf in transforms_list:
            x = tf(img).unsqueeze(0).to(self.device)
            outs.append(torch.softmax(self.model(x), dim=1)[0].cpu())
        return torch.stack(outs).mean(0)

    # 2. Decide: choose a strategy based on confidence
    def decide(self, img):
        p = self.probs_for(img, [self.test_tf])
        conf, idx = p.max(0)
        if conf.item() >= THRESHOLD:
            return self.classes[idx.item()], conf.item(), "direct"

        p = self.probs_for(img, [self.test_tf, self.flip_h, self.flip_v])
        conf, idx = p.max(0)
        if conf.item() >= THRESHOLD:
            return self.classes[idx.item()], conf.item(), "tta"

        return "needs_review", conf.item(), "review"

    # 3. Act: copy the image into the right folder
    def act(self, src, folder):
        dest = Path(OUTPUT_DIR) / folder
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / src.name)

    # Autonomous loop over all images
    def run(self, input_dir=INPUT_DIR):
        paths = [p for p in Path(input_dir).rglob("*")
                 if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        print(f"Found {len(paths)} images. Running...")
        for path in paths:
            self.stats["total"] += 1
            try:
                img = self.perceive(path)
                label, conf, strategy = self.decide(img)
                self.act(path, label)
                self.stats[strategy] += 1
                self.log.append(f"{path.name} -> {label} ({conf:.2f}) [{strategy}]")
            except Exception as e:
                # 4. Errors: log the file and keep going
                self.stats["failed"] += 1
                self.log.append(f"{path.name} -> FAILED ({e})")
        self.evaluate()

    # 4. Evaluate: write the report
    def evaluate(self):
        out = Path(OUTPUT_DIR)
        out.mkdir(exist_ok=True)
        (out / "log.txt").write_text("\n".join(self.log), encoding="utf-8")
        processed = self.stats["total"] - self.stats["failed"]
        auto_rate = (self.stats["direct"] + self.stats["tta"]) / max(processed, 1)
        summary = {**self.stats, "auto_decision_rate": round(auto_rate, 3)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Summary:", summary)
