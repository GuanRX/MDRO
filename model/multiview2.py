import torch
import torch.nn as nn
import torch.nn.functional as F

# from .gae_simple import IGAE_encoder
from .gcn import IGAE_encoder
from .gcn import IGAE_decoder
# from layers.mlfpn_gcn import MLFPN_GCN
from layers.fusion_layer import FusionLayer
from layers.cluster_layer import ClusteringHead
from .loss_mnist2 import Ranking_Loss


class SelfExpressiveLayer(nn.Module):
    def __init__(self, num_samples, init_affinity=None, device='cpu'):
        super(SelfExpressiveLayer, self).__init__()
        self.init_affinity = init_affinity
        self.device = device
        self.affinity_mat = nn.Parameter(torch.randn(num_samples, num_samples), requires_grad=True).to(device)
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_affinity is not None:
            if not isinstance(self.init_affinity, torch.Tensor):
                self.init_affinity = torch.from_numpy(self.init_affinity).float()
            self.affinity_mat.data = self.init_affinity
        # else:
        #     nn.init.constant_(self.affinity_mat, 1.)

    def forward(self, x):
        latent_recon = torch.matmul(self.affinity_mat, x)
        return latent_recon


class SingleViewModel(nn.Module):
    def __init__(self, in_channel, gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, n_samples, n_clusters, use_se, topk, rank_k, theta, device):
        super(SingleViewModel, self).__init__()
        self.use_se = use_se
        self.encoder = IGAE_encoder(gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, in_channel)
        self.decoder = IGAE_decoder(gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, in_channel)
        self.self_expr_layer = SelfExpressiveLayer(n_samples, init_affinity=None, device=device)
        self.rank_k = rank_k
        self.theta = theta

        self.cluster_layer = ClusteringHead(n_clusters, gae_n_enc_3)
        self.mlp = nn.Sequential(
            nn.Linear(gae_n_enc_3, gae_n_enc_3),
            nn.BatchNorm1d(gae_n_enc_3),
            nn.Sigmoid(),
            nn.Dropout(0.3),
        )

        # self.cl = nn.Sequential(
        #     nn.Linear(gae_n_enc_3, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, n_clusters),
        #     nn.Softmax(dim=1)
        # )
        self.c_prototype = nn.Linear(gae_n_enc_3, n_clusters, bias=False)
        self.ranking_loss = Ranking_Loss(num_sample=n_samples)

    def forward(self, x, adj, lambda1=0.0001, lambda2=0.0001, neg=0.001, lambda4=0.001, k=10):
        feat, z_igae_adj = self.encoder(x, adj)
        if self.use_se:
            latent_recon = self.self_expr_layer(feat)
            # latent_drop = self.mlp(latent_recon)
            recon, z_hat_adj  = self.decoder(latent_recon, adj)
        else:
            latent_recon = None
            # latent_drop = self.mlp(feat)
            recon, z_hat_adj = self.decoder(feat, adj)
        q = self.cluster_layer(feat)
        with torch.no_grad():
            w = self.c_prototype.weight.data.clone()
            w = F.normalize(w, dim=1, p=2)  # L2 归一化
            self.c_prototype.weight.copy_(w)

        # C = self.cl(feat)
        C = self.c_prototype(feat)
        S = self.self_expr_layer.affinity_mat  # 自表达系数矩阵 S
        gbar_loss, sims1, simz, ranking_z, ranking_z_cut, psim, psim_cut, filter_z, filter_s, R_s, R_c, G_s, G_c = self.ranking_loss(C, S, lambda1, lambda2,
                                                                                      neg, lambda4, self.rank_k, self.theta)

        # new_adj = (ranking_z_cut > theta).float().detach() #

        new_adj = (filter_z > self.theta).float().detach()  # 0.63 0.6598 0.92


        # new_adj = ranking_z * (ranking_z > theta).float()
        # D = torch.diag(1.0 / (new_adj.sum(dim=1) + 1e-10))  # 计算度矩阵 D
        # new_adj = torch.matmul(D, new_adj)  # 归一化邻接矩阵 # 0.6530 0.6609 0.91

        # X_var = ranking_z.var()
        # gamma = 1.0 / (ranking_z.shape[1] * X_var) if X_var != 0 else 1.0
        # new_adj = torch.exp(-torch.pow(ranking_z, 2) * gamma) * (ranking_z > theta).float() # 0.61

        # alpha = 0.8  # 控制 `G_c` 和 `adj` 的比例
        # new_adj = alpha * new_adj + (1 - alpha) * adj



        new_adj = new_adj * (1 - torch.eye(new_adj.shape[0], device=new_adj.device))

        # print('adj:', torch.diag(adj))
        # print('new_ajd', torch.diag(new_adj))  # 打印 G_c 的对角线元素

        return feat, recon, latent_recon, z_hat_adj, q, gbar_loss, new_adj, R_s, R_c, G_s, G_c, sims1, simz, ranking_z, ranking_z_cut, psim, psim_cut, C
    # def forward(self, x, adj, lambda1=0.0001, lambda2=0.0001, neg=0.001, lambda4=0.001, k=10, theta=0.1):
    #     feat, z_igae_adj = self.encoder(x, adj)
    #
    #     C = self.cl(feat)
    #     S = self.self_expr_layer.affinity_mat  # 自表达系数矩阵 S
    #     gbar_loss, simz, ranking_z, ranking_z_cut, psim, psim_cut, filter_z, filter_s, R_s, R_c, G_s, G_c = self.ranking_loss(C, S, lambda1, lambda2,
    #                                                                                   neg, lambda4, k, theta)
    #
    #     # new_adj = (ranking_z_cut > theta).float().detach() #
    #
    #     new_adj = (filter_z > theta).float().detach()  # 0.63 0.6598 0.92
    #
    #
    #     # new_adj = ranking_z * (ranking_z > theta).float()
    #     # D = torch.diag(1.0 / (new_adj.sum(dim=1) + 1e-10))  # 计算度矩阵 D
    #     # new_adj = torch.matmul(D, new_adj)  # 归一化邻接矩阵 # 0.6530 0.6609 0.91
    #
    #     # X_var = ranking_z.var()
    #     # gamma = 1.0 / (ranking_z.shape[1] * X_var) if X_var != 0 else 1.0
    #     # new_adj = torch.exp(-torch.pow(ranking_z, 2) * gamma) * (ranking_z > theta).float() # 0.61
    #
    #     # alpha = 0.8  # 控制 `G_c` 和 `adj` 的比例
    #     # new_adj = alpha * new_adj + (1 - alpha) * adj
    #
    #
    #
    #     new_adj = new_adj * (1 - torch.eye(new_adj.shape[0], device=new_adj.device))
    #     feat_gbar, _ = self.encoder(x, G_c)  # 现在 `G_c` 已经计算出来了！
    #
    #     # 5️⃣ **残差连接**
    #     beta = 0.1  # 控制 `G_c` 影响力
    #     feat = feat + beta * feat_gbar
    #
    #     if self.use_se:
    #         latent_recon = self.self_expr_layer(feat)
    #         # latent_drop = self.mlp(latent_recon)
    #         recon, z_hat_adj  = self.decoder(latent_recon, adj)
    #     else:
    #         latent_recon = None
    #         # latent_drop = self.mlp(feat)
    #         recon, z_hat_adj = self.decoder(feat, adj)
    #     q = self.cluster_layer(feat)
    #
    #
    #
    #
    #     # print('adj:', torch.diag(adj))
    #     # print('new_ajd', torch.diag(new_adj))  # 打印 G_c 的对角线元素
    #
    #     return feat, recon, latent_recon, z_hat_adj, q, gbar_loss, new_adj, R_s, R_c, G_s, G_c



class MultiViewModel(nn.Module):

    def __init__(self, in_channels, gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, 
                 n_samples, n_clusters, fusion_type, use_se, topk, rank_k, theta, device, epsilon=0.05, sinkhorn_iterations=3):
        super(MultiViewModel, self).__init__()
        self.aes = []
        self.n_samples = n_samples
        for in_c in in_channels:
            self.aes.append(SingleViewModel(in_c, 
                                            gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, 
                                            gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, 
                                            n_samples, n_clusters, use_se, topk, rank_k, theta, device))
        self.aes = nn.ModuleList(self.aes)
        self.fusion_ae = SingleViewModel(sum(in_channels),
                         gae_n_enc_1, gae_n_enc_2, gae_n_enc_3,
                         gae_n_dec_1, gae_n_dec_2, gae_n_dec_3,
                         n_samples, n_clusters, use_se, topk, rank_k, theta, device)

        # 新加的模块
        self.hidden_dims = gae_n_enc_3
        # self.full_graph_module = IGAE(gae_n_enc_1, gae_n_enc_2, gae_n_enc_3, gae_n_dec_1, gae_n_dec_2, gae_n_dec_3, self.hidden_dims)
        # define the fusion module
        self.fusion_module = FusionLayer(self.hidden_dims, len(in_channels), fusion_type)
        # self.fusion_type = fusion_type
        # self.q_fusion_module = FusionLayer(2262, num_views=2, fusion_type=fusion_type)
        # define the clustering layer
        self.cluster_layer = ClusteringHead(n_clusters, self.hidden_dims)
        # self.c_prototypes = nn.ModuleList([
        #     nn.Linear(self.hidden_dims, n_clusters, bias=False) for _ in range(len(in_channels))
        # ])
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        # self.c_prototype = nn.Linear(self.hidden_dims, n_clusters, bias=False)
        self.epsilon = epsilon
        self.sinkhorn_iterations = sinkhorn_iterations
        # self.rank_k = rank_k


    def sinkhorn_knopp(self, out):
        """
        This part of codes borrows from https://github.com/facebookresearch/swav. Thanks very much.
        """
        log_mass = out / self.epsilon
        n_samples, n_clusters = log_mass.shape
        log_rows = -log_mass.new_tensor(float(n_samples)).log()
        log_columns = -log_mass.new_tensor(float(n_clusters)).log()
        for _ in range(50):
            log_mass = log_mass - log_mass.logsumexp(dim=0, keepdim=True) + log_columns
            log_mass = log_mass - log_mass.logsumexp(dim=1, keepdim=True) + log_rows
        return log_mass.exp()


    def forward(self, x, adj, f_x, f_adj, lambda1=0.01, lambda2=0.0001, neg=0.01, lambda4=0.1):

        # 多视图分支
        # z = torch.cat(x, dim=1)
        # merged_adj = torch.mean(torch.stack(adj, dim=0), dim=0)  # 直接取均值
        fusion_feat, fusion_recon, fusion_latent_recon, z_hat_adj, prob, gbar_loss, f_new_adj, R_s, R_c, G_s, G_c, sims1, _, _, f_Gc, psim, psim_cut, f_C = self.fusion_ae(f_x, f_adj)
        fusion_output = [fusion_feat, fusion_recon, fusion_latent_recon]

        output = []
        hidden_pr_list = []
        qs = []
        gbar_losses = []
        new_adjs = []
        Q_list = []
        R_c_list = []
        R_s_list = []
        G_c_list = []
        G_s_list = []
        Lc_list = []


        # 单视图分支
        for i in range(len(x)):
            feat, recon, latent_recon, z_hat_adj, prob, gbar_loss, new_adj, R_s, R_c, G_s, G_c, _, simz, ranking_z, ranking_z_cut, _, _, C = self.aes[i](x[i], adj[i])
            hidden_pr_list.append(feat)
            qs.append(prob)

            # loss1 = self.criterion(ranking_z_cut.detach(), sims1) / self.n_samples
            loss2 = self.criterion(f_Gc.detach(), simz) / self.n_samples  # Lss 最有用
            # label = (psim_cut.detach() + ranking_z_cut.detach()) / 2
            loss3 = self.criterion(ranking_z, f_Gc) / self.n_samples
            # loss4 = self.criterion(psim, psim_cut) / self.n_samples  # Lsi

            # gbar_loss = lambda1 * loss1  + lambda2 * loss2 + neg * loss3  + lambda4 * loss4
            gbar_loss =  lambda2 * loss2 + neg * loss3
            # gbar_loss = loss2 + loss3

            gbar_losses.append(gbar_loss)
            new_adjs.append(new_adj)

            # 归一化 `C` 确保 `S = cosine similarity(H, C)`
            # with torch.no_grad():
            #     w = self.c_prototypes[i].weight.data.clone()
            #     w = F.normalize(w, dim=1, p=2)  # L2 归一化
            #     self.c_prototypes[i].weight.copy_(w)

            # # 归一化 `feat`
            # feat_norm = F.normalize(feat, dim=-1, p=2)
            #
            # # # 计算 `Q_i`
            # Q_i = self.c_prototypes[i](feat_norm)
            # Q_list.append(Q_i)

            # Q_i = self.c_prototypes[i](feat)
            Q_i = C
            Q_list.append(Q_i)
            R_s_list.append(R_s)
            R_c_list.append(R_c)
            G_s_list.append(G_s)
            G_c_list.append(G_c)

            output.append([feat, recon, latent_recon, z_hat_adj])

        combined_feature_pr = self.fusion_module(hidden_pr_list) # 原始view-specific graph的混合graph

        q = self.cluster_layer(combined_feature_pr)

        total_gbar_loss = sum(gbar_losses) / len(gbar_losses)
        with torch.no_grad():
            # T_star = self.sinkhorn_knopp(self.c_prototype(combined_feature_pr).detach()).detach()
            T_star = self.sinkhorn_knopp(f_C.detach()).detach()


    # 计算每个视图的 L_c(Q, T*)
        for i in range(len(x)):
            # Lc_i = self.compute_Lc(Q_list[i], R_c_list[i], R_s_list[i], T_star)  # 直接调用 `compute_Lc()`
            Lc_i = F.cross_entropy(Q_list[i], torch.max(T_star, dim=-1)[1])
            Lc_list.append(Lc_i)

        # 计算总 L_c
        total_Lc = sum(Lc_list)




        return fusion_output, output, qs, [combined_feature_pr, q], total_gbar_loss, total_Lc, new_adjs, f_new_adj



