
import os
import sys
from pathlib import Path
import random
import torch
import numpy as np
import torch.nn.functional as F
from torch.optim import Adam
from time import time
from copy import deepcopy

import warnings

warnings.filterwarnings('ignore')

from dataset import MMDataset, get_config
from utils.evaluation import cluster_accuracy, get_parameter_number, draw_clu
from utils.postprocess import spixel_to_pixel_labels
from torch_clustering import PyTorchKMeans
from model.multiview2 import MultiViewModel

PROJECT_DIR = Path(__file__).resolve().parent
config = get_config(PROJECT_DIR / 'config.json')










def evaluate(y_pre_sp, association_mat, gt):
    if isinstance(y_pre_sp, torch.Tensor):
        y_pre_sp = y_pre_sp.cpu().numpy()
    if isinstance(association_mat, torch.Tensor):
        association_mat = association_mat.cpu().numpy()
    y_pre_pixel = spixel_to_pixel_labels(y_pre_sp, association_mat)
    class_map = y_pre_pixel.reshape(gt.shape)

    indx = np.where(gt != 0)
    y_target = gt[indx]
    y_predict = class_map[indx]
    y_predict, acc, kappa, nmi, ari, pur, ca = cluster_accuracy(y_target, y_predict, return_aligned=True)
    return (acc, kappa, nmi, ari, pur), ca, (indx, y_target.astype(int), y_predict)


def print_table(data, headers, col_width=12):
    num_cols = len(headers)
    col_spacing = 3

    row_format = "".join(["{:>" + str(col_width) + "}"] * (num_cols))
    row_separator = "".join(["{:->" + str(col_width) + "}"] * (num_cols))

    print(row_format.format(*headers))
    print(row_separator.format(*["" for _ in range(num_cols)]))

    for i, row in enumerate(data):
        row_values = [f"{val:.4f}" if isinstance(val, float) else val for val in row]
        print(row_format.format(*row_values))




def train(config, dataset_name, pretrain=True):
    dataset = MMDataset(
        dataset_name,
        config[dataset_name]['mm_data_path'],
        config[dataset_name]['gt_path'],
        config[dataset_name]['n_pc'],
        config[dataset_name]['patch_size'],
        config[dataset_name]['rgb'],
        config[dataset_name]['n_neighbors'],
        config[dataset_name]['n_superpixels'],
    )
    print(dataset)
    if config['remove_bkg']:
        dataset.remove_background()
    n_clusters = dataset.n_classes
    n_samples = len(dataset)
    lr = config['lr']
    device = torch.device(config['device'])
    EPOCH = config['n_epoches']
    if_draw = config['if_draw']

    gae_n_enc_1, gae_n_enc_2, gae_n_enc_3 = config['gae_n_enc_1'], config['gae_n_enc_2'], config['gae_n_enc_3']
    gae_n_dec_1, gae_n_dec_2, gae_n_dec_3 = config['gae_n_dec_1'], config['gae_n_dec_2'], config['gae_n_dec_3']
    refine_k, rate = config[dataset_name]['refine_k'], config[dataset_name]['rate']  # 控制簇内对比学习比例
    alpha_recon, alpha_consist, alpha_contrast = config[dataset_name]['alpha_recon'], config[dataset_name][
        'alpha_consist'], config[dataset_name]['alpha_contrast']
    beta_lgbar, beta_lc = config[dataset_name]['beta_lgbar'], config[dataset_name]['beta_lc']
    rank_k = config[dataset_name]['rank_k']
    theta = config[dataset_name]['theta']
    fusion_type = config['fusion_type']
    use_se = True  # 使用自表达层

    save_path = config['save_path'] + '/' + dataset_name + '.pkl'
    n_views = len(dataset.x)

    x = [torch.from_numpy(it.reshape(n_samples, -1)).float().to(device) for it in dataset.x]
    adj = [torch.from_numpy(it).float().to(device) for it in dataset.adj]
    f_x = dataset.f_x.float().to(device)
    f_adj = torch.from_numpy(dataset.f_adj).float().to(device)

    y = dataset.y
    model = MultiViewModel(
        in_channels=[it.shape[1] for it in x],
        gae_n_enc_1=gae_n_enc_1,
        gae_n_enc_2=gae_n_enc_2,
        gae_n_enc_3=gae_n_enc_3,
        gae_n_dec_1=gae_n_dec_1,
        gae_n_dec_2=gae_n_dec_2,
        gae_n_dec_3=gae_n_dec_3,
        n_samples=n_samples,
        n_clusters=n_clusters,
        fusion_type=fusion_type,
        use_se=use_se,
        topk=refine_k,
        rank_k=rank_k,
        theta=theta,
        device=device).to(device)

    get_parameter_number(model)

    optimizer = Adam(model.parameters(), lr=lr)
    kmeans = PyTorchKMeans(n_clusters=n_clusters, init='k-means++', distributed=True, verbose=False)


    z = torch.cat(x, dim=1)  # 不同模态cat起来的
    y_pred = kmeans.fit_predict(z).cpu().numpy()
    association = dataset.association_mat
    best_feature = z
    if config['remove_bkg']:
        y_pred = dataset.recover_background(y_pred)
    mts, ca, eta = evaluate(y_pred, dataset.association_mat, dataset.gt)

    best_ca = ca
    print('[initial accuracy]')
    print_table([mts], ['ACC', 'Kappa', 'NMI', 'ARI', 'Purity'])

    t0 = time()
    if pretrain:
        print('start training.')
        best_acc = [0] * 5
        for epoch in range(1, EPOCH + 1):
            model.train()
            fusion_output, output, _, combined, total_gbar_loss, total_Lc, _, _ = model(
                x, adj, f_x, f_adj
            )

            recon_loss = 0
            recon_loss += F.mse_loss(fusion_output[1], torch.cat(x, dim=1))
            if use_se:
                recon_loss += F.mse_loss(fusion_output[0], fusion_output[2])
            for v in range(n_views):
                recon_loss += F.mse_loss(output[v][1], x[v])
                if use_se:
                    recon_loss += F.mse_loss(output[v][0], output[v][2])

            loss = 0
            loss += alpha_recon * recon_loss
            loss += beta_lgbar * total_gbar_loss
            loss += beta_lc * total_Lc


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(
                f'Epoch {epoch}: loss = {loss.item()}, recon_loss = {alpha_recon * recon_loss.item()}, lgbar = {beta_lgbar * total_gbar_loss}, lc = {beta_lc * total_Lc}', )

            model.eval()
            with torch.no_grad():
                fusion_output, _, _, combined, _, _, _, _ = model(x, adj, f_x, f_adj)
            combined_feature = combined[0]
            z = fusion_output[0]
            y_pred = kmeans.fit_predict(z).cpu().numpy()

            if config['remove_bkg']:
                y_pred = dataset.recover_background(y_pred)
            mts1, ca, eta = evaluate(y_pred, dataset.association_mat, dataset.gt)
            if mts1[0] > best_acc[0]:
                best_acc = mts1
                best_feature = z
                best_ca = ca
                weights = deepcopy(model.state_dict())
                indx, true, pred = eta
                if if_draw == True:
                    draw_clu(dataset.gt, true, pred, dataset_name,
                             './picture' + '/' + dataset_name + '{}.png'.format(best_acc[0]))

            y_pred = kmeans.fit_predict(combined_feature.detach()).cpu().numpy()  # 不同模态attention融合起来的 dim=1)
            if config['remove_bkg']:
                y_pred = dataset.recover_background(y_pred)
            mts2, ca, eta = evaluate(y_pred, dataset.association_mat, dataset.gt)
            if mts2[0] > best_acc[0]:
                best_acc = mts2
                best_feature = combined_feature
                best_ca = ca
                weights = deepcopy(model.state_dict())
                indx, true, pred = eta
                if if_draw == True:
                    draw_clu(dataset.gt, true, pred, dataset_name,
                             './picture' + '/' + dataset_name + '{}.png'.format(best_acc[0]))
            print_table([best_acc, mts1, mts2], ['ACC', 'Kappa', 'NMI', 'ARI', 'Purity'])

        torch.save(weights, save_path)
        print(f'best weight saved in {save_path}')
        print('finish.')

    return best_acc, time() - t0, best_ca, best_feature, dataset.y


def rand_seed(seed):
    if seed == -1:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)



if __name__ == '__main__':
    os.chdir(PROJECT_DIR)
    name = sys.argv[1] if len(sys.argv) > 1 else 'MDRO'
    metrics = ['ACC', 'Kappa', 'NMI', 'ARI', 'Purity']
    rows = []
    Path('result').mkdir(exist_ok=True)
    if config['if_draw']:
        Path('picture').mkdir(exist_ok=True)
    for seed in config['seeds']:
        rand_seed(seed)
        run = dict(config)
        run['save_path'] = str(Path(run['save_path']) / name / f'seed_{seed}')
        Path(run['save_path']).mkdir(parents=True, exist_ok=True)
        print(f'Seed {seed}')
        result, elapsed, *_ = train(run, run['dataset_name'])
        rows.append(result)
        print(f'Seed {seed} best ACC {result[0]:.9f}, elapsed {elapsed:.2f}s')
    report = [[str(seed), *row] for seed, row in zip(config['seeds'], rows)]
    if len(rows) > 1:
        report.extend([
            ['Mean', *np.mean(rows, axis=0)],
            ['Sample SD', *np.std(rows, axis=0, ddof=1)],
        ])
    print_table(report, ['Seed', *metrics])
