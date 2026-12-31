import pandas as pd
import numpy as np
import os
import json, pickle
import torch
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from utils import TestbedDataset, Tokenizer

# --------------------------------------------------------
# 配置参数 & 蛋白质固定词典
# --------------------------------------------------------
MAX_SMI_LEN = 100
MAX_PROT_LEN = 1000
seq_voc = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
seq_dict = {v: (i + 1) for i, v in enumerate(seq_voc)}
# 模型指定的化学特征维度
STANDARD_CHEM_FEAT_LEN = 125


def seq_cat(prot):
    return [seq_dict.get(ch, 0) for ch in prot]


def seq_to_pad_tensor(seq_list, max_len):
    tensor_list = []
    for seq in seq_list:
        s = seq[:max_len]
        s = s + [0] * (max_len - len(s))
        tensor_list.append(torch.LongTensor(s))
    return torch.stack(tensor_list)


# ========================================================
# 🚀 完美修正：生成 125 维 Morgan 指纹 (与模型架构100%匹配)
# ========================================================
def extract_global_chem_features(smile):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        # 无效分子返回全0向量
        return np.zeros(STANDARD_CHEM_FEAT_LEN, dtype=np.float32)

    # 生成 radius=2, nBits=125 的 Morgan 指纹
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=STANDARD_CHEM_FEAT_LEN)
    return np.array(fp, dtype=np.float32)


# ========================================================
# 原有的图特征提取逻辑
# ========================================================
def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set] + [x not in allowable_set]


def atom_features(atom):
    return np.array(one_of_k_encoding_unk(atom.GetSymbol(),
                                          ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As',
                                           'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se',
                                           'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr',
                                           'Pt', 'Hg', 'Pb', 'Unknown']) +
                    one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
                    one_of_k_encoding_unk(atom.GetFormalCharge(), [-1, -2, 1, 2, 0]) +
                    one_of_k_encoding_unk(atom.GetHybridization(),
                                          [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                                           Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                                           Chem.rdchem.HybridizationType.SP3D2]) +
                    [atom.GetIsAromatic()] + [atom.IsInRing()])


def bond_features(bond):
    bt = bond.GetBondType()
    bond_feats = [0, 0, 0, 0, bond.GetBondTypeAsDouble()]
    if bt == Chem.rdchem.BondType.SINGLE:
        bond_feats = [1, 0, 0, 0, bond.GetBondTypeAsDouble()]
    elif bt == Chem.rdchem.BondType.DOUBLE:
        bond_feats = [0, 1, 0, 0, bond.GetBondTypeAsDouble()]
    elif bt == Chem.rdchem.BondType.TRIPLE:
        bond_feats = [0, 0, 1, 0, bond.GetBondTypeAsDouble()]
    elif bt == Chem.rdchem.BondType.AROMATIC:
        bond_feats = [0, 0, 0, 1, bond.GetBondTypeAsDouble()]
    return np.array(bond_feats)


def smile_to_graph(smile):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return 0, [], [], []
    c_size = mol.GetNumAtoms()
    features = [atom_features(atom) / sum(atom_features(atom)) if sum(atom_features(atom)) != 0 else atom_features(atom)
                for atom in mol.GetAtoms()]
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), {'edge_feats': bond_features(bond)})
             for bond in mol.GetBonds()]
    g = nx.Graph()
    g.add_edges_from(edges)
    g = g.to_directed()
    edge_index, edge_feats = [], []
    for e1, e2, feats in g.edges(data=True):
        edge_index.append([e1, e2])
        edge_feats.append(feats['edge_feats'])
    return c_size, features, edge_index, edge_feats


def calculate_properties(smile):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return 0.0, 0.0
    return Descriptors.TPSA(mol), Descriptors.MolLogP(mol)


# --------------------------------------------------------
# 主程序
# --------------------------------------------------------
if __name__ == "__main__":
    datasets = ['davis', 'kiba',  'BindingDB']
    splits = ['train', 'val', 'test']
    os.makedirs('data/processed', exist_ok=True)
    smile_graph = {}

    for dataset in datasets:
        print(f"\n========== 开始处理数据集: {dataset} ==========")
        dataset_smiles = set()

        for split in splits:
            file_path = f'data/{dataset}_{split}.csv'
            if not os.path.exists(file_path):
                continue
            df = pd.read_csv(file_path)
            smiles_col = 'compound_iso_smiles' if 'compound_iso_smiles' in df.columns else 'SMILES'
            valid_smiles = df[smiles_col].dropna().tolist()
            dataset_smiles.update(valid_smiles)

        if not dataset_smiles:
            print(f"跳过 {dataset}，未找到有效SMILES数据。")
            continue

        for smile in dataset_smiles:
            if smile not in smile_graph:
                smile_graph[smile] = smile_to_graph(smile)

        tokenizer = Tokenizer(Tokenizer.gen_vocabs(list(dataset_smiles)))
        tok_path = f'data/{dataset}_tokenizer.pkl'
        with open(tok_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"✅ 生成Tokenizer: {tok_path}")

        for split in splits:
            file_path = f'data/{dataset}_{split}.csv'
            if not os.path.exists(file_path):
                print(f"⚠️  跳过不存在的文件: {file_path}")
                continue

            df = pd.read_csv(file_path)
            print(f"  处理拆分集: {file_path}")

            smiles_col = 'compound_iso_smiles' if 'compound_iso_smiles' in df.columns else 'SMILES'
            prot_col = 'target_sequence' if 'target_sequence' in df.columns else 'Target Sequence'

            raw_drugs = df[smiles_col].tolist()
            raw_prots = df[prot_col].tolist()

            if 'affinity' in df.columns:
                raw_Y = df['affinity'].tolist()
                threshold = 12.1 if dataset == 'kiba' else 7.0
                raw_DTI = [1.0 if a >= threshold else 0.0 for a in raw_Y]
            elif 'Label' in df.columns:
                raw_DTI = df['Label'].tolist()
                raw_Y = [0.0] * len(raw_DTI)
            else:
                print(f"❌ {file_path} 缺少affinity/Label列，跳过")
                continue

            valid_indices = []
            for idx, (drug, prot) in enumerate(zip(raw_drugs, raw_prots)):
                if pd.notna(drug) and pd.notna(prot):
                    valid_indices.append(idx)

            drugs = [raw_drugs[i] for i in valid_indices]
            prots = [raw_prots[i] for i in valid_indices]
            Y = [raw_Y[i] for i in valid_indices]
            DTI = [raw_DTI[i] for i in valid_indices]

            if not drugs:
                continue

            Prop = [calculate_properties(s) for s in drugs]
            drug_seqs = [tokenizer.parse(s) for s in drugs]
            drug_seqs_tensor = seq_to_pad_tensor(drug_seqs, MAX_SMI_LEN)
            prot_seqs = [seq_cat(p) for p in prots]
            prot_seqs_tensor = seq_to_pad_tensor(prot_seqs, MAX_PROT_LEN)

            # 🔥 极简特征提取：因为已经是标准的125维，所以直接转换即可
            ChemFeats = [extract_global_chem_features(s) for s in drugs]
            ChemFeats_tensor = torch.tensor(np.array(ChemFeats), dtype=torch.float32)

            dataset_obj = TestbedDataset(
                root='data',
                dataset=f'{dataset}_{split}',
                xd=drugs,
                xt=prots,
                y=Y,
                dti=DTI,
                prop=Prop,
                smile_graph=smile_graph,
                drug_seq=drug_seqs_tensor,
                prot_seq=prot_seqs_tensor,
                chem_feat=ChemFeats_tensor
            )

            save_path = f'data/processed/{dataset}_{split}.pt'
            torch.save((dataset_obj.data, dataset_obj.slices), save_path)
            print(f"✅ 保存成功: {save_path} (有效数据量: {len(drugs)})")

    print("\n========== 所有数据集处理完成 ==========")