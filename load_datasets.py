import torch
import torchvision
import torchvision.transforms as transforms

# --- Data augmentation (train) ---
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(), # flip images using random
    transforms.RandomCrop(32, padding=4), # random cropping on images
    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1), # modify colors contrast, luminosity...
    transforms.RandomRotation(10), # apply random rotation
    transforms.ToTensor(), # create tensor pytorch with img
    transforms.Normalize((0.5, 0.5, 0.5), # normalize rgb
                         (0.5, 0.5, 0.5))
])

# --- Testing batch no data augmentation ---
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=train_transform) # apply train transform on 50 000 img of cifar
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True) # Group images into batches of 128 shuffle=True shuffles the data at each epoch, which improves the robustness of learning.

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=test_transform) # Charges 10 000 images from datasets for tests.
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False)

classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck') # This tuple corresponds to the 10 categories in the CIFAR-10 dataset.
