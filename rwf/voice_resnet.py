"""Voice encoder: ResNet293 with SimAM blocks and attentive statistics pooling on 80-d log-Mel features -> 256-d embedding.
Independent implementation of the architecture of the VoxBlink2 ResNet293 model; the parameter names match its checkpoint."""
import torch
import torch.nn as nn
import torchaudio


class SimAMBlock(nn.Module):
    """Two 3x3 convolutions followed by the parameter-free SimAM attention (Yang et al., ICML 2021)."""

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(c_out)
        same = stride == 1 and c_in == c_out
        self.downsample = nn.Sequential() if same else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    @staticmethod
    def simam(x, lam=1e-4):
        d = (x - x.mean((2, 3), keepdim=True)) ** 2
        var = d.sum((2, 3), keepdim=True) / (x.shape[2] * x.shape[3] - 1)
        return x * torch.sigmoid(d / (4 * (var + lam)) + 0.5)

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.simam(self.bn2(self.conv2(h))) + self.downsample(x))


class Trunk(nn.Module):
    def __init__(self, width=64, depths=(10, 20, 64, 3)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, width, 3, 1, 1, bias=False); self.bn1 = nn.BatchNorm2d(width)
        c = width
        for i, n in enumerate(depths):
            out = width * 2 ** i
            blocks = [SimAMBlock(c if k == 0 else out, out, 2 if k == 0 and i > 0 else 1) for k in range(n)]
            setattr(self, "layer%d" % (i + 1), nn.Sequential(*blocks)); c = out
        self.n_stages = len(depths)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        for i in range(self.n_stages):
            x = getattr(self, "layer%d" % (i + 1))(x)
        return x


class AttentiveStats(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.attention = nn.Sequential(nn.Conv1d(dim, hidden, 1), nn.ReLU(), nn.BatchNorm1d(hidden), nn.Conv1d(hidden, dim, 1), nn.Softmax(dim=2))

    def forward(self, x):
        x = x.flatten(1, 2); w = self.attention(x)
        mu = (x * w).sum(2)
        return torch.cat([mu, ((x ** 2 * w).sum(2) - mu ** 2).clamp(min=1e-5).sqrt()], 1)


class VoiceResNet293(nn.Module):
    def __init__(self, width=64, n_mels=80, emb_dim=256):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, n_mels=n_mels)
        self.front = Trunk(width)
        d = width * 8 * (n_mels // 8)
        self.pooling = AttentiveStats(d); self.bottleneck = nn.Linear(2 * d, emb_dim)

    def forward(self, wav):
        x = torch.log(self.mel(wav) + 1e-6)
        x = x - x.mean(2, keepdim=True)
        return self.bottleneck(self.pooling(self.front(x[:, None])))
