# Step 2 of the project: test the saved model on the test split (images it never saw)
import torch
from torch import nn

from data_utils import clean_hidden_folders, get_dataloaders
from engine import test
from model import load_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clean_hidden_folders()
    _, _, test_dl, _ = get_dataloaders()
    model, _ = load_model(device)
    loss_fn = nn.CrossEntropyLoss()
    print("Test results:")
    test(test_dl, model, loss_fn, device)


if __name__ == "__main__":
    main()
