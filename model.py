"""LeNet (Caffe-style) and AlexNet (ImageNet-pretrained) adapted to 1-channel input, 7 classes."""
import torch
import torch.nn as nn
from torchvision import models


class LeNet(nn.Module):
    """Caffe LeNet: conv20(5) - pool - conv50(5) - pool - fc500 - relu - fc(num_classes)."""
    def __init__(self, num_classes=7, in_size=96):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 20, 5), nn.MaxPool2d(2),
            nn.Conv2d(20, 50, 5), nn.MaxPool2d(2))
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, in_size, in_size)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(n, 500), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(500, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_alexnet(num_classes=7, pretrained=True, paper_mode=False):
    """
    pretrained : start from ImageNet weights (as in the paper)
    paper_mode : re-train ONLY the first conv layer and the last FC layer (paper Sec 3.2.3)
    """
    w = models.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.alexnet(weights=w)
    old = m.features[0]                                   # Conv2d(3, 64, 11, stride 4, pad 2)
    new = nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2)
    if pretrained:                                        # gray == R=G=B  ->  sum the 3 channel filters
        new.weight.data = old.weight.data.sum(1, keepdim=True).clone()
        new.bias.data = old.bias.data.clone()
    m.features[0] = new
    m.classifier[6] = nn.Linear(4096, num_classes)        # 1000 -> 7
    if paper_mode:
        for p in m.parameters():
            p.requires_grad = False
        for p in list(m.features[0].parameters()) + list(m.classifier[6].parameters()):
            p.requires_grad = True
    return m


def build_model(name, num_classes=7, pretrained=True, paper_mode=False):
    from common import INPUT_SIZE
    if name == "lenet":
        return LeNet(num_classes, INPUT_SIZE["lenet"])
    if name == "alexnet":
        return build_alexnet(num_classes, pretrained, paper_mode)
    raise ValueError(name)
