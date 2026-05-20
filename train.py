import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from dataloader import MyTestDataset, build_smile_graph_from_dataset, read_cell_feature1
from model import FragSyn
from utils import (
    METRIC_NAMES,
    compute_metrics,
    ensure_dir,
    format_metrics,
    get_five_fold_indices,
    is_better_metrics,
    save_results_csv,
    set_seed,
)

DATASET_PATH = r'./dataset/Dataset.csv'
CELL_FEAT_NPY_PATH = r'./dataset/cell_feat.npy'
CELL2ID_PATH = r'./dataset/cell2id.tsv'
CELL_FEATURES_CSV_PATH = r'./dataset/cell_features.csv'

CACHE_ROOT = './data_cache'
RESULT_DIR = './results'
RESULT_PATH = './results/1.csv'
MODEL_DIR = './results/models'

DATASET_NAME = 'Dataset'
TRAIN_BATCH_SIZE = 128
TEST_BATCH_SIZE = 128
LR = 1e-4
WEIGHT_DECAY = 1e-4
LOG_INTERVAL = 20
NUM_EPOCHS = 150
SEED = 0
DROPOUT = 0.2
N_OUTPUT = 2
HIDDEN_DIM = 256
NUM_LAYERS = 3
REBUILD_PROCESSED = True
MAX_GRAD_NORM = 5.0


def infer_cell_feature_dims(cell_features_csv_path, cell_feat_npy_path):
    _, cell1_dim = read_cell_feature1(cell_features_csv_path)

    cell2 = np.load(cell_feat_npy_path)
    cell2_dim = cell2.shape[0] if cell2.ndim == 1 else cell2.shape[1]
    return cell1_dim, cell2_dim


def remove_processed_files(root, dataset_name):
    processed_dir = os.path.join(root, 'processed')
    for file_name in [dataset_name + '_drug1.pt', dataset_name + '_drug2.pt']:
        file_path = os.path.join(processed_dir, file_name)
        if os.path.exists(file_path):
            os.remove(file_path)


def build_datasets():
    print('开始处理数据')
    cell_features1, _ = read_cell_feature1(CELL_FEATURES_CSV_PATH)
    smile_graph = build_smile_graph_from_dataset(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)
    drug1 = df['drug1'].astype(str).values
    drug2 = df['drug2'].astype(str).values
    cell = df['cell'].astype(str).values
    label = df['label'].astype(int).values

    drug1_data = MyTestDataset(
        root=CACHE_ROOT,
        dataset=DATASET_NAME + '_drug1',
        xd=drug1,
        xt=cell,
        y=label,
        xt_feature1=cell_features1,
        cell_feat_npy_path=CELL_FEAT_NPY_PATH,
        cell2id_path=CELL2ID_PATH,
        smile_graph=smile_graph,
    )

    drug2_data = MyTestDataset(
        root=CACHE_ROOT,
        dataset=DATASET_NAME + '_drug2',
        xd=drug2,
        xt=cell,
        y=label,
        xt_feature1=cell_features1,
        cell_feat_npy_path=CELL_FEAT_NPY_PATH,
        cell2id_path=CELL2ID_PATH,
        smile_graph=smile_graph,
    )

    print('开始训练模型')
    return drug1_data, drug2_data


def infer_graph_feature_dims(dataset):
    sample = dataset[0]
    pharm_in_dim = sample['pharm'].x.shape[1]
    reac_in_dim = sample['pharm', 'react', 'pharm'].edge_attr.shape[1]
    return pharm_in_dim, reac_in_dim


def train_epoch(model, device, drug1_loader_train, drug2_loader_train, optimizer, loss_fn, epoch):
    print('Training on {} samples.'.format(len(drug1_loader_train.dataset)))
    model.train()
    total_loss = 0.0
    total_size = 0

    for batch_idx, (data1, data2) in enumerate(zip(drug1_loader_train, drug2_loader_train)):
        data1 = data1.to(device)
        data2 = data2.to(device)
        y = data1.y.view(-1).long().to(device)

        optimizer.zero_grad()
        output = model(data1, data2)
        loss = loss_fn(output, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_size += batch_size

        if batch_idx % LOG_INTERVAL == 0:
            print(
                'Train epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch,
                    batch_idx * len(data1.y),
                    len(drug1_loader_train.dataset),
                    100.0 * batch_idx / len(drug1_loader_train),
                    loss.item(),
                )
            )

    return total_loss / max(total_size, 1)


@torch.no_grad()
def evaluate(model, device, drug1_loader_test, drug2_loader_test, loss_fn):
    model.eval()
    total_scores = []
    total_labels = []
    total_preds = []
    total_loss = 0.0
    total_size = 0

    print('Make prediction for {} samples.'.format(len(drug1_loader_test.dataset)))
    for data1, data2 in zip(drug1_loader_test, drug2_loader_test):
        data1 = data1.to(device)
        data2 = data2.to(device)
        y = data1.y.view(-1).long().to(device)

        output = model(data1, data2)
        loss = loss_fn(output, y)
        ys = F.softmax(output, dim=1).detach().cpu().numpy()

        predicted_labels = np.argmax(ys, axis=1).tolist()
        predicted_scores = ys[:, 1].tolist()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_size += batch_size

        total_scores.extend(predicted_scores)
        total_preds.extend(predicted_labels)
        total_labels.extend(data1.y.view(-1).cpu().numpy().astype(int).tolist())

    metrics = compute_metrics(total_labels, total_scores, total_preds)
    avg_loss = total_loss / max(total_size, 1)
    return avg_loss, metrics


def main():
    set_seed(SEED)
    ensure_dir(CACHE_ROOT)
    ensure_dir(RESULT_DIR)
    ensure_dir(MODEL_DIR)

    if REBUILD_PROCESSED:
        remove_processed_files(CACHE_ROOT, DATASET_NAME)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('The code uses GPU.' if torch.cuda.is_available() else 'The code uses CPU!!!')
    print('Learning rate:', LR)
    print('Epochs:', NUM_EPOCHS)

    cell1_dim, cell2_dim = infer_cell_feature_dims(CELL_FEATURES_CSV_PATH, CELL_FEAT_NPY_PATH)
    drug1_data, drug2_data = build_datasets()
    pharm_in_dim, reac_in_dim = infer_graph_feature_dims(drug1_data)

    length = len(drug1_data)
    print('length', length)

    fold_indices = get_five_fold_indices(length, SEED)
    result_records = []

    for fold_id, (train_num, test_num) in enumerate(fold_indices, start=1):
        drug1_data_train = drug1_data[train_num]
        drug1_data_test = drug1_data[test_num]
        drug2_data_train = drug2_data[train_num]
        drug2_data_test = drug2_data[test_num]

        drug1_loader_train = DataLoader(drug1_data_train, batch_size=TRAIN_BATCH_SIZE, shuffle=False)
        drug1_loader_test = DataLoader(drug1_data_test, batch_size=TEST_BATCH_SIZE, shuffle=False)
        drug2_loader_train = DataLoader(drug2_data_train, batch_size=TRAIN_BATCH_SIZE, shuffle=False)
        drug2_loader_test = DataLoader(drug2_data_test, batch_size=TEST_BATCH_SIZE, shuffle=False)

        model = FragSyn(
            n_output=N_OUTPUT,
            pharm_in_dim=pharm_in_dim,
            reac_in_dim=reac_in_dim,
            cell1_dim=cell1_dim,
            cell2_dim=cell2_dim,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        ).to(device)

        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True,
        )

        best_epoch = 0
        best_val_metrics = None

        for epoch in range(NUM_EPOCHS):
            train_loss = train_epoch(
                model,
                device,
                drug1_loader_train,
                drug2_loader_train,
                optimizer,
                loss_fn,
                epoch + 1,
            )

            val_loss, val_metrics = evaluate(
                model,
                device,
                drug1_loader_test,
                drug2_loader_test,
                loss_fn,
            )

            scheduler.step(val_metrics['AUC'])

            print(
                'Fold {} Epoch {} TrainLoss {:.6f} ValLoss {:.6f}'.format(
                    fold_id,
                    epoch + 1,
                    train_loss,
                    val_loss,
                )
            )
            print('Fold {} Epoch {} Val {}'.format(fold_id, epoch + 1, format_metrics(val_metrics)))

            if is_better_metrics(val_metrics, best_val_metrics):
                best_epoch = epoch + 1
                best_val_metrics = dict(val_metrics)
                torch.save(
                    model.state_dict(),
                    os.path.join(MODEL_DIR, 'MultiSyn_fold{}_best.pt'.format(fold_id))
                )

        row = {'fold': fold_id, 'best_epoch': best_epoch}
        for metric_name in METRIC_NAMES:
            row[metric_name] = best_val_metrics[metric_name]
        result_records.append(row)

        print('Fold {} Best Val {}'.format(fold_id, format_metrics(best_val_metrics)))

    avg_row = {'fold': 'avg', 'best_epoch': '-'}
    for metric_name in METRIC_NAMES:
        avg_row[metric_name] = sum(row[metric_name] for row in result_records) / len(result_records)
    result_records.append(avg_row)

    save_results_csv(result_records, RESULT_PATH)
    print('Results saved to {}'.format(RESULT_PATH))


if __name__ == '__main__':
    main()