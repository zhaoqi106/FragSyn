import os
import csv
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit import RDConfig
from rdkit import RDLogger
from rdkit.Chem import MACCSkeys
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem.BRICS import FindBRICSBonds
from torch_geometric.data import HeteroData, InMemoryDataset

RDLogger.DisableLog("rdApp.*")
fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)


def read_cell_feature1(cell_feature_csv_path):
    df = pd.read_csv(
        cell_feature_csv_path,
        header=None,
        dtype=str,
        keep_default_na=False,
    )

    if df.shape[1] < 2:
        raise ValueError('cell_features.csv 至少需要两列：第一列 cell id，其余列为特征')

    df = df.replace(r'^\s*$', np.nan, regex=True)
    df = df.dropna(how='all').reset_index(drop=True)

    first_col = df.columns[0]
    df[first_col] = df[first_col].astype(str).str.strip()
    df = df[df[first_col] != ''].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError('cell_features.csv 解析后没有得到有效的细胞系名称')

    feat_df = df.iloc[:, 1:].copy()
    feat_df = feat_df.apply(pd.to_numeric, errors='coerce').fillna(0.0)

    feature_dict = {}
    for idx, row in df.iterrows():
        cell_id = str(row[first_col]).strip()
        if cell_id:
            feature_dict[cell_id] = feat_df.loc[idx].to_numpy(dtype=np.float32)

    if len(feature_dict) == 0:
        raise ValueError('cell_features.csv 解析后没有得到有效的细胞系特征')

    feature_dim = feat_df.shape[1]
    return feature_dict, feature_dim


def onek_encoding_unk(value, choices):
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def pharm_property_types_feats(mol, feature_factory=factory):
    types = [item.split('.')[1] for item in feature_factory.GetFeatureDefs().keys()]
    feats = [item.GetType() for item in feature_factory.GetFeaturesForMol(mol)]
    feat_set = set(feats)

    result = [0] * len(types)
    for idx, feat_type in enumerate(types):
        if feat_type in feat_set:
            result[idx] = 1
    return result


def get_brics_bond_feature(action):
    start_action_bond = int(action[0]) if action[0] not in {'7a', '7b'} else 7
    end_action_bond = int(action[1]) if action[1] not in {'7a', '7b'} else 7

    emb_0 = [0 for _ in range(17)]
    emb_1 = [0 for _ in range(17)]
    emb_0[start_action_bond] = 1
    emb_1[end_action_bond] = 1
    return emb_0 + emb_1


def get_brics_bonds(mol):
    brics_bonds = []
    brics_bonds_rules = []

    for item in FindBRICSBonds(mol):
        a0, a1 = int(item[0][0]), int(item[0][1])
        r0, r1 = item[1][0], item[1][1]

        brics_bonds.append([a0, a1])
        brics_bonds_rules.append([[a0, a1], get_brics_bond_feature([r0, r1])])

        brics_bonds.append([a1, a0])
        brics_bonds_rules.append([[a1, a0], get_brics_bond_feature([r1, r0])])

    result = []
    for bond in mol.GetBonds():
        begin_atom = bond.GetBeginAtomIdx()
        end_atom = bond.GetEndAtomIdx()
        if [begin_atom, end_atom] in brics_bonds:
            result.append([bond.GetIdx(), begin_atom, end_atom])

    return result, brics_bonds_rules


def maccskeys_emb(mol):
    return list(MACCSkeys.GenMACCSKeys(mol))


def get_fragment_feats(mol):
    break_bonds = [mol.GetBondBetweenAtoms(i[0][0], i[0][1]).GetIdx() for i in FindBRICSBonds(mol)]
    fragmented = mol if break_bonds == [] else Chem.FragmentOnBonds(mol, break_bonds, addDummies=False)

    frags_idx_list = Chem.GetMolFrags(fragmented)
    atom_to_pharm = {}
    pharm_features = {}
    pharm_id = 0

    for frag_idx in frags_idx_list:
        for atom_id in frag_idx:
            atom_to_pharm[atom_id] = pharm_id

        try:
            mol_pharm = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, frag_idx))
            emb_0 = maccskeys_emb(mol_pharm)
            emb_1 = pharm_property_types_feats(mol_pharm)
        except Exception:
            emb_0 = [0 for _ in range(167)]
            emb_1 = [0 for _ in range(27)]

        pharm_features[pharm_id] = emb_0 + emb_1
        pharm_id += 1

    return atom_to_pharm, pharm_features


def mol_to_pharm_heterodata(mol):
    atom_to_pharm, pharm_feature_dict = get_fragment_feats(mol)
    reac_idx, brics_rules = get_brics_bonds(mol)

    data = HeteroData()

    pharm_x = []
    for _, feat in sorted(pharm_feature_dict.items(), key=lambda x: x[0]):
        pharm_x.append(feat)
    data['pharm'].x = torch.tensor(pharm_x, dtype=torch.float32)

    pharm_edges = []
    pharm_edge_attr = []

    brics_rule_dict = {}
    for item in brics_rules:
        src_atom, dst_atom = item[0]
        src_pharm = atom_to_pharm[src_atom]
        dst_pharm = atom_to_pharm[dst_atom]
        brics_rule_dict[(src_pharm, dst_pharm)] = item[1]

    for edge_info in reac_idx:
        begin_atom = edge_info[1]
        end_atom = edge_info[2]
        p0 = atom_to_pharm[begin_atom]
        p1 = atom_to_pharm[end_atom]

        pharm_edges.append([p0, p1])
        pharm_edge_attr.append(brics_rule_dict.get((p0, p1), [0] * 34))

        pharm_edges.append([p1, p0])
        pharm_edge_attr.append(brics_rule_dict.get((p1, p0), [0] * 34))

    if len(pharm_edges) == 0:
        data['pharm', 'react', 'pharm'].edge_index = torch.empty((2, 0), dtype=torch.long)
        data['pharm', 'react', 'pharm'].edge_attr = torch.empty((0, 34), dtype=torch.float32)
    else:
        data['pharm', 'react', 'pharm'].edge_index = torch.tensor(pharm_edges, dtype=torch.long).t().contiguous()
        data['pharm', 'react', 'pharm'].edge_attr = torch.tensor(pharm_edge_attr, dtype=torch.float32)

    return data


def build_smile_graph_from_dataset(dataset_path):
    df = pd.read_csv(dataset_path)
    compound_iso_smiles = list(df['drug1'].astype(str)) + list(df['drug2'].astype(str))
    compound_iso_smiles = sorted(set(compound_iso_smiles))

    smile_graph = {}
    for smile in compound_iso_smiles:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            raise ValueError('Invalid SMILES: {}'.format(smile))
        smile_graph[smile] = mol_to_pharm_heterodata(mol)

    return smile_graph


class MyTestDataset(InMemoryDataset):
    def __init__(
        self,
        root='/tmp',
        dataset='_drug1',
        xd=None,
        xt=None,
        y=None,
        xt_feature1=None,
        cell_feat_npy_path=None,
        cell2id_path=None,
        transform=None,
        pre_transform=None,
        smile_graph=None,
    ):
        self.dataset = dataset
        self.cell2id = self.load_cell2id(cell2id_path)
        self.testcell = np.load(cell_feat_npy_path)
        self.cell_feature1_dict = xt_feature1
        self.xd = xd
        self.xt = xt
        self.y = y
        self.smile_graph = smile_graph

        super().__init__(root, transform, pre_transform)

        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir, exist_ok=True)

        if not os.path.isfile(self.processed_paths[0]):
            print('Pre-processed file not found, doing processing...')
            self.process()

        self.data, self.slices = torch.load(self.processed_paths[0])
        print('Loaded:', self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [self.dataset + '.pt']

    def download(self):
        return

    def _download(self):
        return

    def _process(self):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir, exist_ok=True)

    def load_cell2id(self, cell2id_file):
        cell2id = {}
        with open(cell2id_file, 'r', newline='') as file:
            csv_reader = csv.reader(file, delimiter='\t')
            next(csv_reader)
            for row in csv_reader:
                cell_name = str(row[0]).strip()
                cell2id[cell_name] = int(row[1])
        return cell2id

    def get_cell_feature1(self, cell_id):
        cell_id = str(cell_id).strip()
        return self.cell_feature1_dict.get(cell_id, False)

    def get_cell_feature2(self, cell_id):
        cell_id = str(cell_id).strip()
        if cell_id in self.cell2id:
            return self.testcell[self.cell2id[cell_id]]
        return False

    def process(self):
        assert len(self.xd) == len(self.xt) == len(self.y)
        data_list = []

        for drug, target, label in zip(self.xd, self.xt, self.y):
            drug = str(drug).strip()
            target = str(target).strip()
            label = int(label)

            cell1 = self.get_cell_feature1(target)
            if cell1 is False:
                raise ValueError('Cell feature1 not found for target: {}'.format(target))

            cell2 = self.get_cell_feature2(target)
            if cell2 is False:
                raise ValueError('Cell feature2 not found for target: {}'.format(target))

            graph_data = self.smile_graph[drug].clone()

            cell1 = np.asarray(cell1, dtype=np.float32).reshape(1, -1)
            cell2 = np.asarray(cell2, dtype=np.float32)
            if cell2.ndim == 1:
                cell2 = cell2.reshape(1, -1)

            graph_data.cell1 = torch.tensor(cell1, dtype=torch.float32)
            graph_data.cell2 = torch.tensor(cell2, dtype=torch.float32)
            graph_data.y = torch.tensor([label], dtype=torch.long)

            data_list.append(graph_data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print('Saved processed data to:', self.processed_paths[0])