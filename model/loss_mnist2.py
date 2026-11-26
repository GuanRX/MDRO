import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math



def ranking_statistics(s, K, symetric=False):
    self_expression = s.detach()
    if symetric:
        self_expression = self_expression - torch.diagflat(torch.diagonal(self_expression))
    s_sort, indices = torch.topk(self_expression, K, dim=1)
    s_sort_min, _ = torch.min(s_sort, 1)
    mask = torch.greater(self_expression, s_sort_min.unsqueeze(1))
    mask = mask.to(torch.float32).fill_diagonal_(1)
    se = s.clone()
    s = se + torch.finfo(torch.float32).tiny * torch.ones_like(s)
    s_mask = (s / s.detach()) * mask.to(s.device)
    psim = torch.matmul(s_mask, s_mask.T) / K
    return psim



# def check_matrix_distribution(matrix, name="Matrix"):
#     print(f"Checking {name}:")
#     print(f"- Max value: {matrix.max().item()}")
#     print(f"- Min value: {matrix.min().item()}")
#     print(f"- Mean value: {matrix.mean().item()}")
#     print(f"- Standard deviation: {matrix.std().item()}")
#     print(f"- Percentage of values < 0.01: {torch.mean((matrix < 0.01).float()).item() * 100:.2f}%")
#     print("-" * 50)



class Ranking_Loss(nn.Module):
    def __init__(self, num_sample):
        super(Ranking_Loss, self).__init__()
        self.N = num_sample
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.softmax = nn.Softmax(dim=1)
    def forward(self, z1, s, lambda1, lambda2, neg, lambda4, k, theta):
        z1 = z1 / torch.norm(z1, dim=-1, keepdim=True)
        # z2 = z1 / torch.norm(z1, dim=-1, keepdim=True)
        # simz = torch.mm(z1, z2.T)

        # z1 = z1 / torch.norm(z1, dim=-1, keepdim=True)  # 归一化
        #
        # # === 计算 A_c（论文公式）===
        # simz = torch.mm(z1, z1.T)  # 计算 C^T C
        # norm_C_T = torch.norm(z1.T, p='fro')  # ||C^T||
        # norm_C = torch.norm(z1, p='fro')  # ||C||
        # simz = simz / (norm_C_T * norm_C + 1e-10)  # 计算 A_c，防止除零

        simz = torch.mm(z1, z1.T)  # 计算 C^T C

        ranking_z = ranking_statistics(simz, K=k, symetric=True) # Rc
        R_c = ranking_z
        # check_matrix_distribution(ranking_z, "Soft Relation Matrix R_c")

        filter_z = torch.where(ranking_z > theta, torch.ones_like(ranking_z), torch.zeros_like(ranking_z))
        b = ranking_z.clone()
        ranking_z = b + torch.finfo(torch.float32).tiny * torch.ones_like(ranking_z)
        ranking_z_cut = (ranking_z / ranking_z.detach()) * filter_z
        G_c = ranking_z_cut
        # print('unique=', torch.unique(ranking_z_cut))


        sims = (abs(s) + abs(s.t())) / 2
        psim = ranking_statistics(sims, K=k, symetric=True)
        R_s = psim
        # check_matrix_distribution(psim, "Soft Relation Matrix R_s")
        # print('unique=',torch.unique(psim))

        mval, _ = sims.max(dim=1)
        mval = mval.unsqueeze(dim=1)
        sims1 = sims / mval.repeat(1, sims.size(1))

        filter_s = torch.where(psim > theta, torch.ones_like(psim), torch.zeros_like(psim))
        a = psim.clone()
        psim = a + torch.finfo(torch.float32).tiny * torch.ones_like(psim)
        psim_cut = (psim / psim.detach()) * filter_s
        # print('unique=', torch.unique(psim_cut))
        G_s = psim_cut

        loss1 = self.criterion(ranking_z_cut.detach(), sims1)/self.N
        loss2 = self.criterion(psim_cut.detach(), simz)/self.N # Lss 最有用
        label = (psim_cut.detach() + ranking_z_cut.detach())/2
        loss3 = self.criterion(ranking_z, label)/self.N
        loss4 = self.criterion(psim, label)/self.N # Lsi



        loss = lambda1*loss1 + lambda2*loss2 + neg*loss3 * 0 + lambda4*loss4 * 0

        # ranking_z = ranking_statistics(simz, K=30, symetric=True)
        # filter_z = torch.where(ranking_z > theta, torch.ones_like(ranking_z), torch.zeros_like(ranking_z))
        # b = ranking_z.clone()
        # ranking_z = b + torch.finfo(torch.float32).tiny * torch.ones_like(ranking_z)
        # ranking_z_cut = (ranking_z / ranking_z.detach()) * filter_z

        return loss, sims1, simz, ranking_z, ranking_z_cut, psim, psim_cut, filter_z, filter_s, R_s, R_c, G_s, G_c


