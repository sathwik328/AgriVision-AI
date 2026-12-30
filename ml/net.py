"""MobileNetV3-Small, written out here so that only weights (not code) are loaded from the download."""
import os, sys
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safeload import load_state_dict

def div8(v, d=8):
    n = max(d, int(v + d / 2) // d * d)
    return n + d if n < 0.9 * v else n

class HSig(nn.Module):
    def forward(self, x):
        return nn.functional.relu6(x + 3) / 6

class HSwish(nn.Module):
    def __init__(self):
        super().__init__()
        self.sigmoid = HSig()
    def forward(self, x):
        return x * self.sigmoid(x)

class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, div8(c // r)), nn.ReLU(), nn.Linear(div8(c // r), c), HSig())
    def forward(self, x):
        y = self.fc(x.mean((2, 3)))
        return x * y[:, :, None, None]

class Block(nn.Module):
    def __init__(self, inp, hid, out, k, s, se, hs):
        super().__init__()
        self.identity = s == 1 and inp == out
        act = HSwish if hs else nn.ReLU
        dw = [nn.Conv2d(hid, hid, k, s, k // 2, groups=hid, bias=False), nn.BatchNorm2d(hid)]
        pw = [nn.Conv2d(hid, out, 1, bias=False), nn.BatchNorm2d(out)]
        if inp == hid:
            self.conv = nn.Sequential(*dw, act(), SE(hid) if se else nn.Identity(), *pw)
        else:
            self.conv = nn.Sequential(nn.Conv2d(inp, hid, 1, bias=False), nn.BatchNorm2d(hid), act(), *dw, SE(hid) if se else nn.Identity(), act(), *pw)
    def forward(self, x):
        return x + self.conv(x) if self.identity else self.conv(x)

CFG = [[3, 1, 16, 1, 0, 2], [3, 4.5, 24, 0, 0, 2], [3, 3.67, 24, 0, 0, 1], [5, 4, 40, 1, 1, 2], [5, 6, 40, 1, 1, 1], [5, 6, 40, 1, 1, 1],
       [5, 3, 48, 1, 1, 1], [5, 3, 48, 1, 1, 1], [5, 6, 96, 1, 1, 2], [5, 6, 96, 1, 1, 1], [5, 6, 96, 1, 1, 1]]

class MNV3Small(nn.Module):
    def __init__(self, classes=1000):
        super().__init__()
        layers = [nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), HSwish())]
        inp = 16
        for k, t, c, se, hs, s in CFG:
            out, exp = div8(c), div8(inp * t)
            layers.append(Block(inp, exp, out, k, s, se, hs))
            inp = out
        self.features = nn.Sequential(*layers)
        self.conv = nn.Sequential(nn.Conv2d(inp, exp, 1, bias=False), nn.BatchNorm2d(exp), HSwish())
        self.classifier = nn.Sequential(nn.Linear(exp, 1024), HSwish(), nn.Dropout(0.2), nn.Linear(1024, classes))
    def forward(self, x):
        return self.classifier(self.conv(self.features(x)).mean((2, 3)))

def pretrained(path):
    m = MNV3Small()
    m.load_state_dict(load_state_dict(path))
    return m.eval()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def normalise(batch_u8):
    return (batch_u8.permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
