import torch
from src import get_dataloaders, MultiTaskConveAutoEncoder, SpecialLoss, train_model, get_accuracy


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainloader, valloader, testloader, osr_loader, ood_loader, _ = get_dataloaders()

    model = MultiTaskConveAutoEncoder((1, 28, 28), 11).to(device)
    loss_fn = SpecialLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)

    train_model(model, trainloader, valloader, loss_fn, optimizer, device, epochs=1)
    get_accuracy(model, testloader, device)
    get_accuracy(model, osr_loader, device)


if __name__ == "__main__":
    main()
