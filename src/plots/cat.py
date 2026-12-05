"""
Class activation topography (CAT) for EEG model visualization, combining class activity map and topography
Code: Class activation map (CAM) and then CAT

refer to high-star repo on github: 
https://github.com/WZMIAOMIAO/deep-learning-for-image-processing/tree/master/pytorch_classification/grad_cam

Salute every open-source researcher and developer!
"""


from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from torch import Tensor

from plots.cam import GradCAM


# Convolution module
# use conv to capture local features, instead of postion embedding.
class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()

        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (22, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),  # pooling acts as slicing to obtain 'patch' along the time dimension as in ViT
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),  # transpose, conv could enhance fiting ability slightly
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x = x + res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,
                 num_heads=10,
                 drop_p=0.5,
                 forward_expansion=4,
                 forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            )
            ))


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size, n_classes):
        super().__init__()

        # global average pooling
        self.clshead = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes)
        )
        self.fc = nn.Sequential(
            nn.Linear(2440, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, 4)
        )

    def forward(self, x):
        x = torch.flatten(x, 1)
        out = self.fc(x)
        return x, out


class Conformer(nn.Sequential):
    def __init__(self, emb_size=40, depth=6, n_classes=4, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size),
            TransformerEncoder(depth, emb_size), # 输出 (b, 61, 40)
            ClassificationHead(emb_size, n_classes)
        )

# data (288, 1, 22, 1000)
data = np.load('./grad_cam/train_data.npy')
print(data.shape)


nSub = 1

# ! A crucial step for adaptation on Transformer
# reshape_transform  b 61 40 -> b 40 1 61
def reshape_transform(tensor):
    result = rearrange(tensor, 'b (h w) e -> b e (h) (w)', h=1)
    return result


device = torch.device("cpu")
model = Conformer().to(device)

model.load_state_dict(torch.load(f'./model/sub{nSub}.pth', map_location=device, weights_only=True))
target_layers = [model[1]]  # TransformerEncoder 层，输出 (b, 61, 40)
# reshape_transform  b 61 40 -> b 40 1 61
cam = GradCAM(model=model, target_layers=target_layers, use_cuda=False, reshape_transform=reshape_transform)



# TODO: Class Activation Topography (proposed in the paper)
biosemi_montage = mne.channels.make_standard_montage('biosemi64')
index = [37, 9, 10, 46, 45, 44, 13, 12, 11, 47, 48, 49, 50, 17, 18, 31, 55, 54, 19, 30, 56, 29]  # for bci competition iv 2a

# 先建全通道 info 并挂上标准电极位置，再按 index 抽出 22 个通道；
# pick_info 会按名字匹配并复制对应电极坐标，不需要手动改 montage.ch_names / dig
info_full = mne.create_info(ch_names=biosemi_montage.ch_names, sfreq=250., ch_types='eeg')
info_full.set_montage(biosemi_montage)
info = mne.pick_info(info_full, sel=index)


all_cam = []

for i in range(288):
    # data的形状是(288, 1, 22, 1000)
    # test(1,1,22,1000)
    test = torch.as_tensor(data[i:i+1], dtype=torch.float32).requires_grad_(True)
    # grayscale_cam(1,22,1000)
    grayscale_cam = cam(input_tensor=test)
    # grayscale_cam(22,1000)
    grayscale_cam = grayscale_cam[0, :]
    # list of (22,1000)
    # 288个(22,1000)
    all_cam.append(grayscale_cam)


# the mean of all data
# data:(288, 1, 22, 1000)
# test_all_data:(22,1000)
test_all_data = np.squeeze(np.mean(data, axis=0))
# mean_all_test:(22,)
mean_all_test = np.mean(test_all_data, axis=1)

# all_cam:list of (22,1000)
# test_all_cam:(22,1000)
test_all_cam = np.mean(all_cam, axis=0)

# apply cam on the input data，hybrid （混合、融合）的缩写
# hyb_all[ch, t] = 原始信号[ch, t] × CAM权重[ch, t]
# 做时间维度的加权
# test_all_data:(22,1000)
# test_all_cam:(22,1000)
# hyb_all:(22,1000)
hyb_all = test_all_data * test_all_cam
# mean_hyb_all:(22,)
mean_hyb_all = np.mean(hyb_all, axis=1)

fig, (ax1, ax2) = plt.subplots(nrows=2)

# res插值网格分辨率（默认 64）。数值越大，头皮空白区域插值出的像素越密、边缘越平滑，但计算和内存开销也越大
mne.viz.plot_topomap(mean_all_test, info, show=False, axes=ax1, res=1200)
mne.viz.plot_topomap(mean_hyb_all, info, show=False, axes=ax2, res=1200)

out = Path('figures')
out.mkdir(exist_ok=True)
fig.savefig(out / 'cat_topomap.png', dpi=200, bbox_inches='tight')
plt.show()
