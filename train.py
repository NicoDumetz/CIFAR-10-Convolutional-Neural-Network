import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from SimpleCNN import SimpleCNN
from load_datasets import trainloader, testloader, classes

def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train() # pass model in training mode
    total_loss = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad() # resets previous gradient
        outputs = model(inputs) # get model predictions
        loss = criterion(outputs, labels) # Compute the loss
        loss.backward() # Backpropagate
        optimizer.step() # Update weights
        scheduler.step() # Adjust learning rate with the scheduler
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval() # pass the model in evaluation
    correct, total = 0, 0
    with torch.no_grad(): # no gradient computation
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs) # Get predictions.
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item() # Compare them to the true labels.
            total += labels.size(0) # Count how many predictions are correct.
    return 100.0 * correct / total # Return the accuracy in %.


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # load in gpu if available
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss() # loss function
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4) # Adam optimizer with a small weight decay (L2 regularization).

    epochs = 40
    #OneCycleLR increases and then decreases the learning rate during training. Helps the model train faster and avoid local minima.
    scheduler = OneCycleLR(optimizer, max_lr=0.001,
                           steps_per_epoch=len(trainloader),
                           epochs=epochs)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, trainloader, criterion, optimizer, scheduler, device) # Train for one pass on all data.
        acc = evaluate(model, testloader, device) # Evaluate on the test set.
        print(f"Epoch {epoch}/{epochs} | loss: {train_loss:.4f} | test acc: {acc:.2f}%")
    torch.save(model.state_dict(), "cnn_cifar10.pth")
    print("Training complete, model saved as cnn_cifar10.pth")

if __name__ == "__main__":
    main()
