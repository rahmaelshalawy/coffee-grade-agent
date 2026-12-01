# Step 1 of the project: train the model and save the best epoch
import torch
from torch import nn

from config import EPOCHS, LEARNING_RATE, MODEL_PATH
from data_utils import clean_hidden_folders, get_dataloaders
from engine import train, test
from model import CoffeeNeuralNetwork


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using", device)

    clean_hidden_folders()
    train_dl, val_dl, _, classes = get_dataloaders()
    print("Classes:", classes)

    model = CoffeeNeuralNetwork(num_classes=len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for t in range(EPOCHS):
        print(f"\nEpoch {t + 1}\n-------------------------------")
        train(train_dl, model, loss_fn, optimizer, device)
        scheduler.step()
        acc = test(val_dl, model, loss_fn, device)
        if acc > best_acc:
            best_acc = acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, MODEL_PATH)
            print("Saved new best model")

    print(f"\nDone. Best validation accuracy: {best_acc * 100:.1f}%")


if __name__ == "__main__":
    main()
