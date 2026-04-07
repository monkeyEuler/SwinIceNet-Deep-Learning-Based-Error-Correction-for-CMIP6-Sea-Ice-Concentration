from torch.utils.data import Dataset, DataLoader
import numpy as np
import os


class DatasetTrain(Dataset):
    def __init__(self, root_path_target, data_path_target, root_path_correction, data_path_correction, flag, seq_len,
                 correction_len, root_path_anomaly, data_path_anomaly, add_anomaly):
        self.root_path_target = root_path_target  # 观测数据文件路径
        self.data_path_target = data_path_target  # 观测数据文件名称
        self.path_target = os.path.join(self.root_path_target, self.data_path_target)

        self.root_path_correction = root_path_correction  # 模式数据文件路径
        self.data_path_correction = data_path_correction  # 模式数据文件名称
        self.path_correction = os.path.join(self.root_path_correction, self.data_path_correction)

        self.add_anomaly = add_anomaly  # 是否添加异常值
        if self.add_anomaly:
            self.root_path_anomaly = root_path_anomaly  # 异常值训练数据文件路径
            self.data_path_anomaly = data_path_anomaly  # 异常值训练数据文件名称
            self.path_anomaly = os.path.join(self.root_path_anomaly, self.data_path_anomaly)

        self.seq_len = seq_len  # 模型输入数据长度：输入t-2、t-1、t 天数据 seq_len=3
        self.correction_len = correction_len  # 模型校正数据长度： 校正第t天数据 seq_len=1

        self.flag = flag

        assert flag in ['train', 'val']

        self.__read_data__()

    def __read_data__(self):
        start_date = 1979  # 训练数据开始时间
        end_date = 2019  # 训练+测试数据结束时间
        num_total = (end_date - start_date + 1) * 12

        self.source_target = np.load(self.path_target)['sic'][:num_total, :, :]  # 加载观测数据
        self.source_correction = np.load(self.path_correction)['sic'][:num_total, :, :]  # 加载模式数据
        if self.add_anomaly:
            self.source_anomaly = np.load(self.path_anomaly)['sic_anomaly'][:num_total, :, :]  # 加载异常值

        num_train = (2014 - start_date + 1) * 12  # 计算训练数据长度
        num_val = (end_date - 2015 + 1) * 12  # 计算验证数据长度
        assert num_train + num_val == num_total

        if self.flag == 'train':
            self.len = num_train

            self.target_data = self.source_target[:num_train, :, :]  # 加载观测数据对应的训练数据
            self.correction_data = self.source_correction[:num_train, :, :]  # 加载模式数据对应的训练数据
            if self.add_anomaly:
                self.anomaly_data = self.source_anomaly[:num_train, :, :]
        else:
            num_val += (self.seq_len - self.correction_len)    # 需要训练数据最后 self.seq_len - self.correction_len的数据、这样才能计算验证集第一天的数据
            self.len = num_val

            self.target_data = self.source_target[num_train - (self.seq_len - self.correction_len):, :, :]  # 加载观测数据对应的验证数据
            self.correction_data = self.source_correction[num_train - (self.seq_len - self.correction_len):, :, :]  # 加载模式数据对应的验证数据
            if self.add_anomaly:
                self.anomaly_data = self.source_anomaly[num_train - (self.seq_len - self.correction_len):, :, :]

        assert self.target_data.shape[0] == self.len, "观测数据长度不匹配"
        assert self.correction_data.shape[0] == self.len, "模式数据长度不匹配"
        if self.add_anomaly:
            assert self.anomaly_data.shape[0] == self.len, "anomaly数据长度不匹配"

    def __getitem__(self, index):
        e_begin = index  # 模型输入数据的开始指针位置
        e_end = e_begin + self.seq_len  # 模型输入数据的结束指针位置
        d_begin = e_end - self.correction_len  # 模型输出对照数据的开始指针位置
        d_end = e_begin + self.seq_len  # 模型输出对照数据的结束指针位置

        x = self.correction_data[e_begin:e_end, :, :]  # 模型输入数据选取
        y = self.target_data[d_begin:d_end, :, :]  # 模型输出对照数据选取
        anomaly = []
        if self.add_anomaly:
            anomaly = self.anomaly_data[e_begin:e_end, :, :]

        return x, y, anomaly

    def __len__(self):
        return self.len - self.seq_len + 1  # 这个指针集合的长度


class DatasetTest(Dataset):
    def __init__(self, root_path_target, data_path_target, root_path_correction, data_path_correction, flag, seq_len,
                 correction_len, root_path_anomaly, data_path_anomaly, add_anomaly):
        self.root_path_target = root_path_target
        self.data_path_target = data_path_target
        self.path_target = os.path.join(self.root_path_target, self.data_path_target)

        self.root_path_correction = root_path_correction
        self.data_path_correction = data_path_correction
        self.path_correction = os.path.join(self.root_path_correction, self.data_path_correction)

        self.add_anomaly = add_anomaly
        if self.add_anomaly:
            self.root_path_anomaly = root_path_anomaly
            self.data_path_anomaly = data_path_anomaly
            self.path_anomaly = os.path.join(self.root_path_anomaly, self.data_path_anomaly)

        self.seq_len = seq_len
        self.correction_len = correction_len

        assert flag in ['region']
        self.__read_data__()

    def __read_data__(self):
        start_date = 2020
        end_date = 2024
        num_total = (end_date - start_date + 1) * 12 + self.seq_len - self.correction_len
        self.len = num_total

        self.target_data = np.load(self.path_target)['sic'][-num_total:, :, :]
        self.correction_data = np.load(self.path_correction)['sic'][-num_total:, :, :]
        if self.add_anomaly:
            self.anomaly_data = np.load(self.path_anomaly)['sic_anomaly'][-num_total:, :, :]

        assert self.target_data.shape[0] == self.len, "观测数据长度不匹配"
        assert self.correction_data.shape[0] == self.len, "模式数据长度不匹配"
        if self.add_anomaly:
            assert self.anomaly_data.shape[0] == self.len, "anomaly数据长度不匹配"

    def __getitem__(self, index):
        e_begin = index
        e_end = e_begin + self.seq_len
        d_begin = e_end - self.correction_len
        d_end = e_begin + self.seq_len

        x = self.correction_data[e_begin:e_end, :, :]
        y = self.target_data[d_begin:d_end, :, :]
        anomaly = []
        if self.add_anomaly:
            anomaly = self.anomaly_data[e_begin:e_end, :, :]

        return x, y, anomaly

    def __len__(self):
        return self.len - self.seq_len + 1


class DatasetPred(Dataset):
    def __init__(self, root_path_pre, data_path_pre, root_path_correction, data_path_correction, flag, seq_len,
                 correction_len, root_path_anomaly, data_path_anomaly, root_path_anomaly_in_pre,
                 data_path_anomaly_in_pre, add_anomaly):
        self.root_path_pre = root_path_pre
        self.data_path_pre = data_path_pre
        self.path_pre = os.path.join(self.root_path_pre, self.data_path_pre)

        self.root_path_correction = root_path_correction
        self.data_path_correction = data_path_correction
        self.path_correction = os.path.join(self.root_path_correction, self.data_path_correction)

        self.add_anomaly = add_anomaly
        if self.add_anomaly:
            self.root_path_anomaly0 = root_path_anomaly
            self.data_path_anomaly0 = data_path_anomaly
            self.path_anomaly0 = os.path.join(self.root_path_anomaly0, self.data_path_anomaly0)

            self.root_path_anomaly1 = root_path_anomaly_in_pre
            self.data_path_anomaly1 = data_path_anomaly_in_pre
            self.path_anomaly1 = os.path.join(self.root_path_anomaly1, self.data_path_anomaly1)

        self.seq_len = seq_len
        self.correction_len = correction_len

        assert flag in ['pred']
        self.__read_data__()

    def __read_data__(self):
        start_date = 2025
        end_date = 2100
        num_total = (end_date - start_date + 1) * 12 + self.seq_len - self.correction_len
        self.len = num_total

        self.pred_data0 = np.load(self.path_correction)['sic'][-(self.seq_len - self.correction_len):, :, :]
        self.pred_data1 = np.load(self.path_pre)['sic']
        self.pred_data = np.concatenate((self.pred_data0, self.pred_data1), axis=0)
        if self.add_anomaly:
            self.pred_anomaly_data0 = np.load(self.path_anomaly0)['sic_anomaly'][-(self.seq_len - self.correction_len):, :, :]
            self.pred_anomaly_data1 = np.load(self.path_anomaly1)['sic_anomaly']
            self.pred_anomaly_data = np.concatenate((self.pred_anomaly_data0, self.pred_anomaly_data1), axis=0)

        assert self.pred_data.shape[0] == self.len, "预测数据长度不匹配"
        if self.add_anomaly:
            assert self.pred_anomaly_data.shape[0] == self.len, "anomaly数据长度不匹配"

    def __getitem__(self, index):
        e_begin = index
        e_end = e_begin + self.seq_len

        x = self.pred_data[e_begin:e_end, :, :]
        anomaly = []
        if self.add_anomaly:
            anomaly = self.pred_anomaly_data[e_begin:e_end, :, :]

        return x, anomaly

    def __len__(self):
        return self.len - self.seq_len + 1


if __name__ == "__main__":
    pass

