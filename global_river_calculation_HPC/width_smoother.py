import numpy as np
import abc
import numpy as np
import pandas as pd


try:
    from statsmodels.nonparametric.smoothers_lowess import lowess
except ImportError:
    lowess = None
    print("Warning: can't import statsmodels")

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern
except ImportError:
    GaussianProcessRegressor = None
    print("Warning: can't import sklearn")

def HampelFilter(x0, window_size=7, n=3):
    """
    纯Python实现的Hampel滤波
    series: pandas.Series 或 numpy.array
    window_size: 滑动窗口大小
    n: 判定倍数（通常为3）
    """
    x0=np.array(x0)
    x=x0.copy()
    m=len(x)
    k = 1.4826  # scaling factor for Gaussian distribution
    for i in range(m):
        start = max(i - window_size//2, 0)
        end = min(i + window_size//2, m - 1)
        median_x=np.median(x0[start:end+1])
        mad=np.median(np.abs(x0[start:end+1]-median_x))
        if np.abs(x0[i]-median_x)>n*k*mad:
            x[i]=median_x
    return x
# ========== 抽象基类 ==========
class BaseSmoother(abc.ABC):
    """所有平滑器的抽象基类"""
    @abc.abstractmethod
    def smooth(self, t, y):
        """输入时间 t 与数据 y，返回平滑结果"""
        pass


# ========== 1. 高斯核平滑 ==========
class GaussianKernelSmoother(BaseSmoother):
    def __init__(self, h):
        """
        h: 核带宽（时间单位）
        """
        self.h = h

    def smooth(self, t, y):
        t = np.asarray(t)
        y = np.asarray(y)
        n = len(t)
        y_s = np.empty(n, dtype=float)
        for i in range(n):
            dt = t - t[i]
            w = np.exp(-0.5 * (dt / self.h)**2)
            w_sum = w.sum()
            y_s[i] = np.sum(w * y) / w_sum if w_sum != 0 else y[i]
        return y_s


# ========== 2. 时间加权中值 ==========
class TimeWeightedMedianSmoother(BaseSmoother):
    def __init__(self, h):
        self.h = h

    @staticmethod
    def weighted_median(values, weights):
        sorter = np.argsort(values)
        v_sorted = values[sorter]
        w_sorted = weights[sorter]
        cumw = np.cumsum(w_sorted)
        cutoff = cumw[-1] / 2.0
        idx = np.searchsorted(cumw, cutoff)
        return v_sorted[min(idx, len(v_sorted)-1)]

    def smooth(self, t, y):
        t = np.asarray(t)
        y = np.asarray(y)
        n = len(t)
        y_s = np.empty(n, dtype=float)
        for i in range(n):
            dt = np.abs(t - t[i])
            w = np.exp(-0.5 * (dt / self.h)**2)
            y_s[i] = self.weighted_median(y, w)
        return y_s


# ========== 3. 连续时间指数平滑（双向） ==========
class ContinuousExpSmoother(BaseSmoother):
    def __init__(self, tau=7.0, bidirectional=True):
        """
        tau: 时间常数（平滑程度）
        bidirectional: 若为 True，则从左→右与右→左各做一次再平均
        """
        self.tau = tau
        self.bidirectional = bidirectional

    def _smooth_oneway(self, t, y):
        n = len(t)
        s = np.empty(n, dtype=float)
        s[0] = y[0]
        for i in range(1, n):
            dt = abs(t[i] - t[i-1])
            alpha = 1 - np.exp(-dt / self.tau)
            s[i] = s[i-1] * (1 - alpha) + alpha * y[i]
        return s

    def smooth(self, t, y):
        t = np.asarray(t)
        y = np.asarray(y)
        s_forward = self._smooth_oneway(t, y)
        if not self.bidirectional:
            return s_forward
        s_backward = self._smooth_oneway(t[::-1], y[::-1])[::-1]
        return 0.5 * (s_forward + s_backward)


# ========== 4. Gaussian Process 平滑 ==========
class GPSmoother(BaseSmoother):
    def __init__(self, kernel="RBF", length_scale=1.0, noise=1e-2):
        """
        kernel: "RBF" 或 "Matern"
        length_scale: 平滑长度尺度
        noise: 观测噪声方差
        """
        if GaussianProcessRegressor is None:
            raise ImportError("需要安装 scikit-learn 才能使用 Gaussian Process 平滑器。")
        self.kernel_type = kernel
        self.length_scale = length_scale
        self.noise = noise
        if kernel == "RBF":
            self.kernel = RBF(length_scale=length_scale)
        elif kernel == "Matern":
            self.kernel = Matern(length_scale=length_scale, nu=1.5)
        else:
            raise ValueError("未知 kernel 类型")

    def smooth(self, t, y):
        t = np.asarray(t).reshape(-1, 1)
        y = np.asarray(y)
        gp = GaussianProcessRegressor(kernel=self.kernel, alpha=self.noise**2)
        gp.fit(t, y)
        y_pred, _ = gp.predict(t, return_std=True)
        return y_pred


# ========== 5. LOESS / LOWESS ==========
class LowessSmoother(BaseSmoother):
    def __init__(self, time_window=42.0):
        """
        frac: 平滑比例（0~1），控制窗口大小
        """
        if lowess is None:
            raise ImportError("需要安装 statsmodels 才能使用 LOWESS 平滑器。")
        self.time_window = time_window

    def smooth(self, t, y):
        # print(self.time_window/(t[-1]-t[0]))
        result = lowess(y, t, frac=self.time_window/(t[-1]-t[0]), return_sorted=False)
        return result

# ========== 工厂函数（可选） ==========
def GetSmoother(name, **kwargs):
    """
    name: 'gaussian', 'median', 'exp', 'gp', 'lowess'
    """
    mapping = {
        "gaussian": GaussianKernelSmoother,
        "median": TimeWeightedMedianSmoother,
        "exp": ContinuousExpSmoother,
        "gp": GPSmoother,
        "lowess": LowessSmoother
    }
    if name not in mapping:
        raise ValueError(f"未知平滑器名称: {name}")
    return mapping[name](**kwargs)
