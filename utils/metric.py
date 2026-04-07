import numpy as np



def metric(mask, area, pred, true):
    assert pred.shape == true.shape, "预测值与真实值形状不一致"
    assert mask.shape == (pred.shape[-2], pred.shape[-1]), "掩码形状不匹配"
    assert area.shape == (pred.shape[-2], pred.shape[-1]), "面积矩阵形状不匹配"

    mask = mask.astype(bool)
    time, H, W = pred.shape

    # 展开成一维并用掩码过滤
    valid_pred = pred[:, mask]  # shape = (time, n_points)
    valid_true = true[:, mask]  # shape = (time, n_points)
    area_flat = area[mask].flatten()  # shape = (n_points,)

    # --- RMSE & MAE ---
    error = valid_pred - valid_true
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))

    # --- IIEE ---
    iiee_total = 0.0
    for t in range(time):
        ice_pred = (pred[t, mask] >= 0.15)
        ice_true = (true[t, mask] >= 0.15)
        iiee1 = np.sum(area_flat[(~ice_pred) & ice_true])
        iiee2 = np.sum(area_flat[ice_pred & (~ice_true)])
        iiee_total += iiee1 + iiee2
    iiee = (iiee_total / time) / 1e12

    # --- NSE ---
    y_mean = np.mean(valid_true)
    numerator = np.sum((valid_true - valid_pred) ** 2)
    denominator = np.sum((valid_true - y_mean) ** 2)
    nse = 1 - numerator / denominator if denominator != 0 else np.nan

    # --- CC（合并所有时间点的整体相关系数）---
    x_all = valid_pred.reshape(-1)
    y_all = valid_true.reshape(-1)

    if np.std(x_all) == 0 or np.std(y_all) == 0:
        cc = np.nan
    else:
        cc = np.corrcoef(x_all, y_all)[0, 1]

    return rmse, mae, iiee, nse, cc


if __name__ == '__main__':
    pass

