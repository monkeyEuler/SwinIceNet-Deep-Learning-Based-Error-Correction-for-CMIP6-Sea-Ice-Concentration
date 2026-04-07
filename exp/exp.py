import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

from torch import optim
from torch.utils.data import DataLoader
from typing import Dict, Type, Tuple

from tqdm import tqdm

from data.data_loader import DatasetPred, DatasetTrain, DatasetTest


from utils.loss import MaskedMSELoss
from utils.metric import metric
from utils.tools import EarlyStopping, adjust_learning_rate

from models.conv_lstm import ConvLSTMSIC
from models.ice_BCNet import Ice_BCNet
from models.unet import UNet
from models.swinIceNet import SwinIceNet
from models.swinIceNet_noRes import SwinIceNet_noRes


class Exp:
    def __init__(self, args):
        self.args = args
        self.device = self.args.device
        self.model = self._build_model()

    def _build_model(self) -> nn.Module:
        """根据参数构建模型"""
        model_dict: Dict[str, Type[nn.Module]] = {
            'UNet': UNet,
            'ConvLSTM': ConvLSTMSIC,
            'SwinIceNet': SwinIceNet,
            'SwinIceNet_noRes': SwinIceNet_noRes,
            'Ice_BCNet': Ice_BCNet,
        }

        if self.args.model not in model_dict:
            raise ValueError(f"模型 '{self.args.model}' 未定义！")

        model = model_dict[self.args.model](self.args).to(self.device)
        return model

    def _get_data(self, flag: str) -> Tuple[torch.utils.data.Dataset, DataLoader]:
        """根据 flag 获取数据集和数据加载器"""
        dataset_dict = {
            'train': DatasetTrain,
            'val': DatasetTrain,
            'region': DatasetTest,
            'pred': DatasetPred
        }
        if flag not in dataset_dict:
            raise ValueError(f"flag '{flag}' 无效！")

        if flag == 'train':
            shuffle_flag = True
            drop_last = True
        else:
            shuffle_flag = False
            drop_last = False

        root_path_target = self.args.root_path_target
        root_path_correction = self.args.root_path_correction

        data_path_target = self.args.data_path_target
        data_path_correction = self.args.data_path_correction

        root_path_anomaly = self.args.root_path_anomaly
        data_path_anomaly = self.args.data_path_anomaly
        add_anomaly = self.args.add_anomaly

        if flag == 'pred':
            root_path_anomaly_in_pre = self.args.root_path_anomaly_in_pre
            data_path_anomaly_in_pre = self.args.data_path_anomaly_in_pre
            root_path_pre = self.args.root_path_pre
            data_path_pre = self.args.data_path_pre
            data_set = dataset_dict[flag](
                root_path_pre=root_path_pre,
                data_path_pre=data_path_pre,
                root_path_correction=root_path_correction,
                data_path_correction=data_path_correction,
                flag=flag,
                seq_len=self.args.seq_len,
                correction_len=self.args.correction_len,
                root_path_anomaly=root_path_anomaly,
                data_path_anomaly=data_path_anomaly,
                root_path_anomaly_in_pre=root_path_anomaly_in_pre,
                data_path_anomaly_in_pre=data_path_anomaly_in_pre,
                add_anomaly=add_anomaly
            )
        else:
            data_set = dataset_dict[flag](
                root_path_target=root_path_target,
                root_path_correction=root_path_correction,
                data_path_target=data_path_target,
                data_path_correction=data_path_correction,
                flag=flag,
                seq_len=self.args.seq_len,
                correction_len=self.args.correction_len,
                root_path_anomaly=root_path_anomaly,
                data_path_anomaly=data_path_anomaly,
                add_anomaly=add_anomaly
            )
        print(f"{flag} 数据集大小: {len(data_set)}")

        data_loader = DataLoader(
            data_set,
            batch_size=self.args.batch_size,
            shuffle=shuffle_flag,
            drop_last=drop_last,
        )
        return data_set, data_loader

    def _select_optimizer(self) -> optim.Optimizer:
        """选择优化器"""
        if self.args.model == 'SwinUNet':
            return optim.AdamW(self.model.parameters(), lr=self.args.learning_rate,  betas=(0.9, 0.999), weight_decay=0.000001)
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self) -> nn.Module:
        """根据传入的损失函数名称选择损失函数"""
        if self.args.loss_name == 'mse':
            return nn.MSELoss()
        elif self.args.loss_name == 'mask_mse':
            return MaskedMSELoss(self.args.mask_data)
        else:
            raise ValueError(f"损失函数 '{self.args.loss_name}' 未定义！可选项: ['mse', 'mask_mse']")

    def _move_to_device_train(self, batch_x, batch_y, batch_anomaly):
        """将数据移动到设备并转换为 float32"""
        if isinstance(batch_anomaly, list):
            batch_anomaly = torch.tensor([0], device=self.device, dtype=torch.float32)
        else:
            batch_anomaly = batch_anomaly.to(self.device).float()

        return batch_x.to(self.device).float(), batch_y.to(self.device).float(), batch_anomaly

    def _move_to_device_pred(self, batch_x, batch_anomaly):
        """将数据移动到设备并转换为 float32"""
        if isinstance(batch_anomaly, list):
            batch_anomaly = torch.tensor([0], device=self.device, dtype=torch.float32)
        else:
            batch_anomaly = batch_anomaly.to(self.device).float()

        return batch_x.to(self.device).float(), batch_anomaly

    def _adjust_warmup_lr(self, optimizer, current_step, warmup_steps):
        """调整学习率预热"""
        initial_lr = self.args.learning_rate * 0.1
        new_lr = initial_lr + (self.args.learning_rate - initial_lr) * (current_step / warmup_steps)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr

        return new_lr

    # ========================================模型验证========================================
    def vali(self, vali_loader: DataLoader, criterion: nn.Module, flag, epoch) -> float:
        """验证模型性能"""
        self.model.eval()
        total_loss = []
        vali_loader = tqdm(vali_loader, file=sys.stdout)
        rmse = []

        with torch.no_grad():
            for batch_x, batch_y, batch_anomaly in vali_loader:
                batch_x, batch_y, batch_anomaly = self._move_to_device_train(batch_x, batch_y, batch_anomaly)
                pred = self.model(batch_x, batch_anomaly)
                loss = criterion(pred, batch_y)
                total_loss.append(loss.item())

                rmse.append(self.rmse(pred, batch_y))
                if flag == 'vali':
                    vali_loader.desc = "[vali epoch {}] loss: {:.4f} rmse: {:.4f}".format(epoch, sum(total_loss) / len(
                        total_loss), sum(rmse) / len(
                        rmse))
                elif flag == 'region':
                    vali_loader.desc = "[region epoch {}] loss: {:.4f} rmse: {:.4f}".format(epoch, sum(total_loss) / len(
                        total_loss), sum(rmse) / len(
                        rmse))
                else:
                    sys.exit(1)
                if not torch.isfinite(loss):
                    print('WARNING: non-finite loss, ending training ', loss)
                    sys.exit(1)

        avg_loss = torch.mean(torch.tensor(total_loss)).item()
        self.model.train()
        return avg_loss

    # ========================================模型训练========================================
    def train(self, setting: str):
        """训练模型"""
        _, train_loader = self._get_data(flag='train')
        _, vali_loader = self._get_data(flag='val')
        _, test_loader = self._get_data(flag='region')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, delta=0.00001)  # 针对MSE损失函数
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        adjust = False
        current_step = 0
        warmup_steps = len(train_loader) * self.args.warmup_epochs
        for param_group in model_optim.param_groups:
            param_group['lr'] = self.args.learning_rate * 0.1

        train_start = time.time()

        for epoch in range(self.args.train_epochs):
            train_loader = tqdm(train_loader, file=sys.stdout)
            self.model.train()
            train_loss = []
            rmse = []

            for step, (batch_x, batch_y, batch_anomaly) in enumerate(train_loader, 1):
                batch_x, batch_y, batch_anomaly = self._move_to_device_train(batch_x, batch_y, batch_anomaly)
                model_optim.zero_grad()
                pred = self.model(batch_x, batch_anomaly)
                loss = criterion(pred, batch_y)
                loss.backward()
                model_optim.step()
                train_loss.append(loss.item())

                current_step += 1
                if current_step <= warmup_steps:
                    self._adjust_warmup_lr(model_optim, current_step, warmup_steps)
                    adjust = False
                    if current_step == warmup_steps:
                        adjust = True
                else:
                    adjust = True

                rmse.append(self.rmse(pred, batch_y))
                current_lr = model_optim.param_groups[0]['lr']
                train_loader.desc = "[train epoch {}] loss: {:.4f} rmse: {:.4f} Learning_rate {:.7f}".format(epoch,
                                                                                                             sum(train_loss) / len(
                                                                                                                 train_loss),
                                                                                                             sum(rmse) / len(
                                                                                                                 rmse),
                                                                                                             current_lr)

                if not torch.isfinite(loss):
                    print('WARNING: non-finite loss, ending training ', loss)
                    sys.exit(1)
            if adjust:
                adjust_learning_rate(model_optim, epoch + 2, self.args)

            vali_loss = self.vali(vali_loader, criterion, 'vali', epoch)
            _ = self.vali(test_loader, criterion, 'region', epoch)

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                break

        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device, weights_only=True))

        train_end = time.time()
        use_time = train_end - train_start
        print('Train use time: {:.2f}s'.format(use_time))
        return use_time, test_loader

    # ========================================模型测试========================================
    def test(self, setting: str, test_loader) -> None:
        """测试模型性能"""
        self.model.eval()
        preds, trues = self._run_test(test_loader, setting)
        rmse, mae, iiee, nse, cc = self._calculate_metrics(preds, trues)
        self._save_results(setting, rmse, mae, iiee, nse, cc)

    def _run_test(self, test_loader: DataLoader, setting):
        folder_path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(folder_path, exist_ok=True)
        save_path_preds = os.path.join(self.args.checkpoints, setting, 'test_corrections.npy')
        save_path_trues = os.path.join(self.args.checkpoints, setting, 'test_trues.npy')

        preds = []
        trues = []
        rmse = []
        test_loader = tqdm(test_loader, file=sys.stdout)
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_anomaly) in enumerate(test_loader):
                batch_x, batch_y, batch_anomaly = self._move_to_device_train(batch_x, batch_y, batch_anomaly)
                pred = self.model(batch_x, batch_anomaly)

                rmse.append(self.rmse(pred, batch_y))
                pred = pred.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()

                test_loader.desc = "[region] rmse: {:.4f}".format(sum(rmse) / len(rmse))

                pred = pred.reshape(-1, pred.shape[-2], pred.shape[-1])
                true = true.reshape(-1, true.shape[-2], true.shape[-1])

                preds.append(pred)
                trues.append(true)

            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
        np.save(save_path_preds, preds)
        np.save(save_path_trues, trues)

        return preds, trues

    def _calculate_metrics(self, preds, trues):
        """计算评估指标"""
        rmse, mae, iiee, nse, cc = metric(self.args.mask_data, self.args.area_data, preds, trues)
        print(
            f'rmse: {rmse:.4f}, mae: {mae:.4f}, iiee: {iiee:.2f}, nse: {nse:.4f}, cc:{cc:.4f}')
        return rmse, mae, iiee, nse, cc

    def _save_results(self, setting, rmse, mae, iiee, nse, cc):
        """保存测试结果"""
        folder_path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(folder_path, exist_ok=True)

        results = {
            'rmse': rmse,
            'mae': mae,
            'iiee': iiee,
            'nse': nse,
            'cc': cc
        }
        save_file = os.path.join(self.args.checkpoints, setting, 'test_criteria.npz')
        np.savez(save_file, results=results)

    # ========================================模型预测========================================
    def predict(self, setting: str) -> float:
        """加载模型并进行预测"""
        pred_start = time.time()

        _, pred_loader = self._get_data(flag='pred')
        self._load_best_model(setting)
        preds = self._run_prediction(pred_loader)
        self._save_predictions(setting, preds)

        pred_end = time.time()
        use_time = pred_end - pred_start
        print(f'Prediction use time: {use_time:.2f}s')
        return use_time

    def _load_best_model(self, setting: str) -> None:
        path = os.path.join(self.args.checkpoints, setting)
        best_model_path = os.path.join(path, 'checkpoint.pth')
        try:
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device, weights_only=True))
        except FileNotFoundError:
            raise FileNotFoundError(f"模型文件 {best_model_path} 未找到！")
        except Exception as e:
            raise RuntimeError(f"加载模型失败: {str(e)}")

    def _run_prediction(self, pred_loader: DataLoader):
        """运行预测并返回结果"""
        self.model.eval()
        preds, trues = [], []
        pred_loader = tqdm(pred_loader, file=sys.stdout)
        with torch.no_grad():
            for batch_x, batch_anomaly in pred_loader:
                batch_x, batch_anomaly = self._move_to_device_pred(batch_x, batch_anomaly)

                pred = self.model(batch_x, batch_anomaly)
                pred = pred.detach().cpu().numpy()
                pred = pred.reshape(-1, pred.shape[-2], pred.shape[-1])
                preds.append(pred)
                pred_loader.desc = "[prediction]"

        preds = np.concatenate(preds, axis=0)
        return preds

    def _save_predictions(self, setting: str, preds) -> None:
        """保存预测结果"""
        folder_path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(folder_path, exist_ok=True)

        save_path_preds = os.path.join(folder_path, 'preds.npy')
        np.save(save_path_preds, preds)

    def rmse(self, pred, true):
        mask = self.args.mask_data  # (448, 304)
        assert pred.shape == true.shape, "预测值与真实值形状不一致"
        assert mask.shape == (pred.shape[-2], pred.shape[-1]), "掩码形状不匹配"

        mask = mask.astype(bool)

        B, T, H, W = pred.shape
        pred_2d = pred.reshape(B * T, H, W)
        true_2d = true.reshape(B * T, H, W)

        valid_pred = pred_2d[:, mask]  # shape: (B*T, N_valid)
        valid_true = true_2d[:, mask]  # shape: (B*T, N_valid)

        # --- RMSE ---
        error = valid_pred - valid_true
        rmse = torch.sqrt(torch.mean(error ** 2))
        return rmse.item()
