import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # CNN Convolutional neural network
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1) # 3 rgb inputs and 64 feature map
        self.bn1 = nn.BatchNorm2d(64) # normalisation of activations to make train more stable
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1) # take 64 feature map out 128
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 128, 3, padding=1) # to refine feature map values
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2) # downsampling, reduce the image by 2 in width and height and select only the important values
        self.dropout = nn.Dropout(0.5) # disable 50 % of nodes during training (avoid overfitting)
        self.act = nn.LeakyReLU(0.1) # avoid dead neuron. neuron = x > 0 ? x : alpha*x
        self.fc1 = nn.Linear(512 * 1 * 1, 512) # take output of the last conv2d features map of size 512
        self.fc2 = nn.Linear(512, 10) # output one of the array from load_datasets.py

    def forward(self, x):
        # apply conv2d and normalisation on each value of them feature map, then apply leakyrelu on nodes and finnally apply pooling on the image to reduce them by 2
        x = self.pool(self.act(self.bn1(self.conv1(x))))
        x = self.pool(self.act(self.bn2(self.conv2(x))))
        x = self.pool(self.act(self.bn3(self.conv3(x))))
        x = self.pool(self.act(self.bn4(self.conv4(x))))
        x = self.pool(self.act(self.bn5(self.conv5(x))))
        x = self.act(self.bn6(self.conv6(x))) # no pooling because the size is 1 x 1
        x = torch.flatten(x, 1) # multiply feature map by the size of img, but here it's just 512 * 1 * 1
        x = self.dropout(self.act(self.fc1(x))) # apply dropout only when model.train()
        x = self.fc2(x) # return output nodes
        return x
