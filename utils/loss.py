import numpy as np
import torch
from torch import nn


class MaskedMSELoss(nn.Module):

    def __init__(self, mask):
        super(MaskedMSELoss, self).__init__()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)
        self.register_buffer('mask', mask.unsqueeze(0).unsqueeze(1))

    def forward(self, pred, target):
        mask = self.mask.to(pred.device)

        # 计算平方误差并应用掩膜
        loss = (pred - target) ** 2
        loss = loss * mask

        # 只在有效区域上取平均
        return torch.sum(loss) / torch.sum(mask)
