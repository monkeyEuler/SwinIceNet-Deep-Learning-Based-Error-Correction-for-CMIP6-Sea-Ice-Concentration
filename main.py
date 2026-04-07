import argparse
import os
import random

import numpy as np
import torch
from exp.exp import Exp

# 通用
parser = argparse.ArgumentParser(description='correction CMIP')
parser.add_argument('--seq_len', type=int, default=18, help='input sequence length')
parser.add_argument('--model', type=str, default='SwinUNet_no', help='UNet, ConvLSTM, SwinIceNet, SwinIceNet_noRes, Ice_BCNet')
parser.add_argument('--batch_size', type=int, default=4, help='batch size of traiwn input data')
parser.add_argument('--learning_rate', type=float, default=0.0005, help='initial optimizer learning rate')
parser.add_argument('--train_epochs', type=int, default=200, help='train epochs')
parser.add_argument('--seed', type=int, default=42, help='Setting random seed')

parser.add_argument('--correction_len', type=int, default=1, help='correction sequence length')
parser.add_argument('--loss_name', type=str, default='mse', help='mse, mask_mse')
parser.add_argument('--warmup_epochs', type=int, default=20, help='warmup epochs')
parser.add_argument('--patience', type=int, default=20, help='early stopping patience')
parser.add_argument('--add_anomaly', type=bool, default=False, help='should anomaly be added')
parser.add_argument('--checkpoints', type=str, default='../Experiment/Demo', help='location of model checkpoints')

parser.add_argument('--root_path_target', type=str, default='./observation/reference/',
                    help='root path of the target data file')
parser.add_argument('--root_path_mask', type=str, default='./observation/mask/',
                    help='root path of the mask data file')
parser.add_argument('--root_path_area', type=str, default='./observation/area/',
                    help='root path of the area data file')
parser.add_argument('--root_path_correction', type=str, default='./inter_data/CanESM5/',
                    help='root path correction data file')
parser.add_argument('--root_path_pre', type=str, default='./inter_data/CanESM5/',
                    help='root path of the pred data file')
parser.add_argument('--data_path_target', type=str, default='sic.npz', help='target data file')
parser.add_argument('--data_path_correction', type=str, default='ssp245_train.npz', help='correction data file')
parser.add_argument('--data_path_pre', type=str, default='ssp245_pre.npz', help='pred data file')


# 不需要改动
parser.add_argument('--root_path_anomaly', type=str, default='../Preprocessing/anomaly_data/GFDL_CM4/',
                    help='root path of the anomaly data file')
parser.add_argument('--data_path_anomaly', type=str, default='ssp245_train_anomaly.npz', help='anomaly data file')
parser.add_argument('--root_path_anomaly_in_pre', type=str, default='../Preprocessing/anomaly_data/GFDL_CM4/',
                    help='root path anomaly in pred')
parser.add_argument('--data_path_anomaly_in_pre', type=str, default='ssp245_pre_anomaly.npz',
                    help='anomaly in pred data file')

# UNet
parser.add_argument('--base_c', type=int, default=64, help='base channel')

# ConvLstm
parser.add_argument('--out_channels', type=int, nargs='+', default=[64, 32, 32, 16], help='ConvLstm out channels')
parser.add_argument('--kernel_size', type=int, nargs='+', default=[(3, 3), (3, 3), (3, 3), (3, 3)], help='ConvLstm kernel size')
parser.add_argument('--num_layers', type=int, default=4, help='ConvLstm num layers')

# Swin-transformer
parser.add_argument('--depths', type=int, nargs='+', default=(2, 4, 2, 2, 2, 4, 2), help='Swin transformer depths')
parser.add_argument('--num_heads', type=int, nargs='+', default=(2, 4, 8, 16, 8, 4, 2), help='Swin transformer num heads')
parser.add_argument('--embed_dim', type=int, default=32, help='Swin transformer embed dim')

args = parser.parse_args()
# 配置cuda 加载mask、area
args.device = torch.device('cuda')

folder_path_mask = os.path.join(args.root_path_mask, 'mask.npy')
args.mask_data = np.load(folder_path_mask)

folder_path_area = os.path.join(args.root_path_area, 'area.npy')
args.area_data = np.load(folder_path_area)

def setup_seed(seed=42):
    print(f"Setting random seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)


setup_seed(args.seed)

cmip_name = os.path.basename(os.path.dirname(args.root_path_correction))

# 保存训练信息
setting = 'md-{}_bs-{}_sl-{}_cl-{}_ln-{}_an-{}_lr-{}_cn-{}_te-{}'.format(
    args.model,
    args.batch_size,
    args.seq_len,
    args.correction_len,
    args.loss_name,
    args.add_anomaly,
    args.learning_rate,
    cmip_name,
    args.train_epochs
)

# 开始训练测试
exp = Exp(args)

print('>' * 20 + 'start training : {}'.format(setting) + '<' * 20)
train_time, test_loader = exp.train(setting)

print('>' * 20 + 'testing' + '<' * 20)
exp.test(setting, test_loader)

print('>' * 20 + 'predict' + '<' * 20)
exp.predict(setting)

torch.cuda.empty_cache()
