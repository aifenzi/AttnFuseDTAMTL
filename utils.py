import os
import numpy as np
from math import sqrt
from scipy import stats
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader
from sklearn.metrics import auc, precision_recall_curve
from sklearn.metrics import average_precision_score
from torch_geometric import data as DATA
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm.auto import tqdm
import re
from typing import List

# 【修复】引入 lifelines 用于高效计算 CI，避免 MemoryError
try:
    from lifelines.utils import concordance_index
except ImportError:
    concordance_index = None


class Tokenizer:
    NUM_RESERVED_TOKENS = 32
    SPECIAL_TOKENS = ('<sos>', '<eos>', '<pad>', '<mask>', '<sep>', '<unk>')
    SPECIAL_TOKENS += tuple([f'<t_{i}>' for i in range(len(SPECIAL_TOKENS), 32)])  # saved for future use

    PATTEN = re.compile(r'\[[^\]]+\]'
                        # only some B|C|N|O|P|S|F|Cl|Br|I atoms can omit square brackets
                        r'|B[r]?|C[l]?|N|O|P|S|F|I'
                        r'|[bcnops]'
                        r'|@@|@'
                        r'|%\d{2}'
                        r'|.')

    ATOM_PATTEN = re.compile(r'\[[^\]]+\]'
                             r'|B[r]?|C[l]?|N|O|P|S|F|I'
                             r'|[bcnops]')

    @staticmethod
    def gen_vocabs(smiles_list):
        smiles_set = set(smiles_list)
        vocabs = set()

        for a in tqdm(smiles_set):
            vocabs.update(re.findall(Tokenizer.PATTEN, a))

        return vocabs

    def __init__(self, vocabs):
        special_tokens = list(Tokenizer.SPECIAL_TOKENS)
        vocabs = special_tokens + sorted(set(vocabs) - set(special_tokens), key=lambda x: (len(x), x))
        self.vocabs = vocabs
        self.i2s = {i: s for i, s in enumerate(vocabs)}
        self.s2i = {s: i for i, s in self.i2s.items()}

    def __len__(self):
        return len(self.vocabs)

    def parse(self, smiles, return_atom_idx=False):
        l = []
        if return_atom_idx:
            atom_idx = []
        for i, s in enumerate(('<sos>', *re.findall(Tokenizer.PATTEN, smiles), '<eos>')):
            if s not in self.s2i:
                a = 3  # 3 for <mask> !!!!!!
            else:
                a = self.s2i[s]
            l.append(a)

            if return_atom_idx and re.fullmatch(Tokenizer.ATOM_PATTEN, s) is not None:
                atom_idx.append(i)
        if return_atom_idx:
            return l, atom_idx
        return l

    def get_text(self, predictions):
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.tolist()

        smiles = []
        for p in predictions:
            s = []
            for i in p:
                c = self.i2s[i]
                if c == '<eos>':
                    break
                s.append(c)
            smiles.append(''.join(s))

        return smiles


# ----------------------------------------------------
# TestbedDataset 类
# ----------------------------------------------------
class TestbedDataset(InMemoryDataset):
    def __init__(self, root='/tmp', dataset='davis',
                 xd=None, xdt=None, xt=None, y=None,
                 dti=None, prop=None,  # <--- DTI 和 PROP 参数
                 transform=None, pre_transform=None, smile_graph=None, ECFP_DIM=1024):  # 兼容可能的 ECFP 传参

        # root is required for save preprocessed data, default is '/tmp'
        super(TestbedDataset, self).__init__(root, transform, pre_transform)
        # benchmark dataset, default = 'davis'
        self.dataset = dataset
        self.pad_token = Tokenizer.SPECIAL_TOKENS.index('<pad>')
        self.ECFP_DIM = ECFP_DIM  # 保存 ECFP 维度

        if os.path.isfile(self.processed_paths[0]):
            print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
            self.data, self.slices = torch.load(self.processed_paths[0])

            # 简单检查加载的数据是否包含 ECFP，如果代码依赖它的话
            # if not hasattr(self.data, 'ecfp'):
            #     print("Warning: Loaded data does not contain 'ecfp' attribute.")
        else:
            print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
            # 将新的参数传递给 process 方法
            self.process(xd, xdt, xt, y, dti, prop, smile_graph)
            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        return [self.dataset + '.pt']

    def download(self):
        # Download to `self.raw_dir`.
        pass

    def _download(self):
        pass

    def _process(self):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

    def process(self, xd, xdt, xt, y, dti, prop, smile_graph):
        # 断言更新，确保所有六个列表长度相同
        assert (len(xd) == len(xt) and len(xt) == len(y) == len(xdt) and len(y) == len(dti) and len(y) == len(
            prop)), "The six lists must be the same length!"

        # --- ECFP 加载逻辑 (如果存在对应的 ECFP 文件) ---
        # 注意：这需要您先运行 preprocess_ecfp.py 生成 .npy 文件
        ecfp_path = os.path.join(self.root, f'{self.dataset}_ecfp_{self.ECFP_DIM}.npy')
        ecfp_features = None
        if os.path.exists(ecfp_path):
            print(f"Loading ECFP features from {ecfp_path}...")
            ecfp_features = np.load(ecfp_path)
            if len(ecfp_features) != len(xd):
                raise ValueError(f"ECFP count {len(ecfp_features)} does not match data count {len(xd)}")
        else:
            print(f"Warning: ECFP file {ecfp_path} not found. 'ecfp' attribute will be missing.")
        # ------------------------------------------------

        smi = pad_sequence(xdt, batch_first=True, padding_value=self.pad_token)
        data_list = []
        data_len = len(xd)
        for i in range(data_len):
            if i % 1000 == 0:
                print('Preparing data in Pytorch Format: {}/{}'.format(i + 1, data_len))
            smiles = xd[i]
            target = xt[i]
            labels = y[i]
            # --- 获取新的标签值 ---
            dti_label = dti[i]
            prop_label = prop[i]
            # -----------------------

            tok_smi = smi[i]
            tok_smi = tok_smi.tolist()
            c_size, features, edge_index, edge_feats = smile_graph[smiles]

            # --- GCNData 初始化 ---
            GCNData = DATA.Data(x=torch.Tensor(features),
                                edge_index=torch.LongTensor(edge_index).transpose(1, 0),
                                edge_attr=torch.Tensor(edge_feats),
                                y=torch.FloatTensor([labels]))  # DTA 标签

            GCNData.target = torch.LongTensor([target])
            GCNData.target_seq = torch.LongTensor([tok_smi])
            GCNData.__setitem__('c_size', torch.LongTensor([c_size]))

            # --- 关键修改: 存储新的 DTI 和 Property 标签 ---
            # DTI 标签 (二元分类)
            GCNData.dti_label = torch.FloatTensor([dti_label])
            # Property 标签 (LogS/LogP, 长度为 2 的向量)
            GCNData.prop_label = torch.FloatTensor(prop_label)

            # --- 存储 ECFP 特征 (如果存在) ---
            if ecfp_features is not None:
                GCNData.ecfp = torch.FloatTensor([ecfp_features[i]])  # 保持维度 (1, 1024) 或 (1024,) 取决于模型需求
                # 如果模型期望 (B, 1024)，DataLoader 会自动堆叠，这里通常存为 (1024,)
                GCNData.ecfp = torch.FloatTensor(ecfp_features[i])
                # ----------------------------------------------------

            data_list.append(GCNData)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]
        print('Data preparation Done!. Saving to file.')
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


def logging(msg, FLAGS):
    fpath = os.path.join(FLAGS.log_dir, f"log_{FLAGS.dataset_name}.txt")
    with open(fpath, "a") as fw:
        fw.write("%s\n" % msg)


def save_best_model(mse_loss, model, best_mse, model_path):
    if mse_loss < best_mse:
        best_mse = mse_loss
        torch.save(model.state_dict(), model_path)
        print("Best model saved!")


def rmse(y, f):
    rmse = sqrt(((y - f) ** 2).mean(axis=0))
    return rmse


def mse(y, f):
    mse = ((y - f) ** 2).mean(axis=0)
    return mse


def pearson(y, f):
    rp = np.corrcoef(y, f)[0, 1]
    return rp


def spearman(y, f):
    rs = stats.spearmanr(y, f)[0]
    return rs


# 【核心修复】重写 get_cindex，使用 lifelines 避免 MemoryError
def get_cindex(Y, P):
    """
    计算一致性指数 (Concordance Index)。
    使用 lifelines 库进行 O(N log N) 计算，替代原有的 O(N^2) 矩阵计算，
    彻底解决大数据集下的内存溢出问题。
    """
    if concordance_index is None:
        error_msg = (
            "\n\n"
            "==================================================================\n"
            "  错误: 缺少 'lifelines' 库！\n"
            "  原有的 CI 计算方法会导致内存溢出 (MemoryError)。\n"
            "  请立即安装 lifelines 库以继续运行：\n"
            "      pip install lifelines\n"
            "==================================================================\n"
        )
        raise ImportError(error_msg)

    # 确保输入是 1D 数组
    Y = np.array(Y).reshape(-1)
    P = np.array(P).reshape(-1)

    return concordance_index(Y, P)


def r_squared_error(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    y_pred_mean = [np.mean(y_pred) for y in y_pred]

    mult = sum((y_pred - y_pred_mean) * (y_obs - y_obs_mean))
    mult = mult * mult

    y_obs_sq = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))
    y_pred_sq = sum((y_pred - y_pred_mean) * (y_pred - y_pred_mean))

    return mult / float(y_obs_sq * y_pred_sq)


def get_k(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)

    return sum(y_obs * y_pred) / float(sum(y_pred * y_pred))


def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)

    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    upp = sum((y_obs - (k * y_pred)) * (y_obs - (k * y_pred)))
    down = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))

    return 1 - (upp / float(down))


def get_rm2(ys_orig, ys_line):
    r2 = r_squared_error(ys_orig, ys_line)
    r02 = squared_error_zero(ys_orig, ys_line)
    return r2 * (1 - np.sqrt(np.absolute((r2 * r2) - (r02 * r02))))


def get_auc(y_true, y_pred):
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    roc_aupr = auc(recall, precision)
    return roc_aupr


def get_aupr(predictions, true_labels, threshold):
    """Calculate Area Under Precision-Recall Curve (AUPR) at a given threshold."""
    # This function is retained from original, but standard sklearn metrics are used in training/test scripts for DTI
    binary_pred = (predictions > threshold).astype(int)
    binary_true = (true_labels > threshold).astype(int)

    # Calculate AUPR
    return average_precision_score(binary_true, binary_pred)
