# 构造单图的网络
# CT、PET 模态的图数据在构造超图时进行融合，即 CT 的子图和 PET 的子图作为超图的基本元素

#-*- coding:utf-8 -*-
import torch
import pandas as pd
from collections import defaultdict
from torch_geometric.data import Data
from torch_geometric.data import InMemoryDataset
from torch_geometric.data import Batch
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from torch_geometric.nn import GraphConv,TopKPooling, ResGatedGraphConv, EdgePooling, GatedGraphConv
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.nn.norm import LayerNorm
import torch.nn.functional as F     #在 PyTorch 中，torch.nn.functional 模块包含了许多神经网络的函数，比如激活函数（如 ReLU、Sigmoid）、损失函数（如交叉熵损失）、池化函数、归一化函数等
import numpy as np






class FinalModel(torch.nn.Module):
    def __init__(self, channel, num_features, device):
        super(FinalModel, self).__init__()
        self.device = device
        self.conv01 = GCNConv(num_features, channel)
        self.bn01 = torch.nn.BatchNorm1d(channel)
        self.pool1 = TopKPooling(channel, ratio=0.6)
 
        self.conv11 = GCNConv(channel, channel)
        self.bn11 = torch.nn.BatchNorm1d(channel)
        self.pool2 = TopKPooling(channel)

        self.conv21 = GCNConv(channel, channel)
        self.bn21 = torch.nn.BatchNorm1d(channel)
        self.pool3 = TopKPooling(channel)
        
        self.conv = GCNConv(channel, channel)
        self.bn = torch.nn.BatchNorm1d(channel)
        self.pool = TopKPooling(channel)

        # 定义线性层
        self.lin1 = torch.nn.Linear(channel * 2, channel)
        self.lin2 = torch.nn.Linear(channel, channel // 2)
        self.lin3 = torch.nn.Linear(channel // 2, 1)
        self.act1 = torch.nn.ReLU()#ELU
        self.act2 = torch.nn.ReLU()#ELU

        self.dropout = torch.nn.Dropout(p=0.5)

    def forward(self, data_ct, data_pt):
        x_ct, edge_index_ct, batch_ct = data_ct.x, data_ct.edge_index, data_ct.batch
        x_pt, edge_index_pt, batch_pt = data_pt.x, data_pt.edge_index, data_pt.batch
        
        x_ct1 = self.conv01(x_ct, edge_index_ct)
        x_ct1 = self.bn01(x_ct1)
        x_ct1 = F.relu(x_ct1)
        x_ct1, edge_index_ct, _, batch_ct, _, _ = self.pool1(x_ct1, edge_index_ct, None, batch_ct)
   
        x_pt1 = self.conv01(x_pt, edge_index_pt)
        x_pt1 = self.bn01(x_pt1)
        x_pt1 = F.relu(x_pt1)
        x_pt1, edge_index_pt, _, batch_pt, _, _ = self.pool1(x_pt1, edge_index_pt, None, batch_pt)
   
   
        x_ct2 = self.conv11(x_ct1, edge_index_ct)
        x_ct2 = self.bn11(x_ct2)
        x_ct2 = F.relu(x_ct2)
        x_ct2, edge_index_ct, _, batch_ct, _, _ = self.pool2(x_ct2, edge_index_ct, None, batch_ct)

        x_pt2 = self.conv11(x_pt1, edge_index_pt)
        x_pt2 = self.bn11(x_pt2)
        x_pt2 = F.relu(x_pt2)
        x_pt2, edge_index_pt, _, batch_pt, _, _ = self.pool2(x_pt2, edge_index_pt, None, batch_pt)


        x_ct3 = self.conv21(x_ct2, edge_index_ct)
        x_ct3 = self.bn21(x_ct3)
        x_ct3 = F.relu(x_ct3)
        x_ct3, edge_index_ct, _, batch_ct, _, _ = self.pool3(x_ct3, edge_index_ct, None, batch_ct)

        x_pt3 = self.conv21(x_pt2, edge_index_pt)
        x_pt3 = self.bn21(x_pt3)
        x_pt3 = F.relu(x_pt3)
        x_pt3, edge_index_pt, _, batch_pt, _, _ = self.pool3(x_pt3, edge_index_pt, None, batch_pt)

        
        combined_x = torch.cat([x_ct3, x_pt3], dim=0)
        combined_edge_index = self.create_combined_edge_index(
            edge_index_ct, edge_index_pt,
            batch_ct, batch_pt
            )
        
        batch_for_combined_ct = batch_ct.clone()
        batch_for_combined_pt = batch_pt.clone()
        
        # 合并 batch 张量
        batch_combined = torch.cat([batch_for_combined_ct, batch_for_combined_pt], dim=0)

        x_combined = self.conv(combined_x, combined_edge_index)
        x_combined = self.bn(x_combined)
        x_combined = F.relu(x_combined)
        x_combined, combined_edge_index, _, batch_combined, _, _ = self.pool(x_combined, combined_edge_index, None, batch_combined)

        out = torch.cat([global_mean_pool(x_combined, batch_combined), global_max_pool(x_combined, batch_combined)], dim=1)
        
        out = self.lin1(out)
        out = self.act1(out)
        out = self.lin2(out)
        out = self.act2(out)
        out = self.dropout(out)
        out = self.lin3(out).squeeze(1)  # 输出对数风险比，不需要归一化
        
        return out


    def create_combined_edge_index(self, edge_index1, edge_index2, batch1, batch2):
        # 确保所有输入张量都在同一个设备上
        batch1 = batch1.to(self.device)
        batch2 = batch2.to(self.device)
        
        # 获取每个病人图的节点数
        num_nodes_per_patient = [
            torch.bincount(batch1),
            torch.bincount(batch2)
        ]
        
        # 累积节点数，用于偏移
        # current_sum = 0
        current_sum = torch.tensor(0, device=self.device)  # 初始化为张量
        cumsum = []
        offsets = []    # 用于记录累计偏移量的列表
        for i in range(2):
            if i == 0:
                cumsum.append(torch.cumsum(num_nodes_per_patient[i], dim=0).to(self.device))
            else:
                current_sum += num_nodes_per_patient[i-1].sum()
                cumsum.append(torch.cumsum(num_nodes_per_patient[i], dim=0).to(self.device) + current_sum)
            
            offsets.append(current_sum.clone().detach().to(self.device))
            # print(f"i={i} 下的 cumsum: {cumsum}")

        combined_edge_index = []
        
        # 为每个病人图生成内部图之间的边
        for i in range(len(num_nodes_per_patient[0])):
            # # 每个图的节点范围
            starts = []
            for j in range(2):
                if i==0 and j==0:
                    starts.append(0)
                elif i==0 and j!=0:
                    starts.append(cumsum[j-1][-1])
                else:
                    starts.append(cumsum[j][i-1])
                
            ends = [cumsum[j][i] for j in range(2)]
                       
            # 生成所有图对之间的边
            # for g1 in range(6):
            #     for g2 in range(6):
            for g1 in range(1):
                for g2 in range(g1 + 1, 2):
                    start_g1 = starts[g1]
                    end_g1 = ends[g1]
                    start_g2 = starts[g2]
                    end_g2 = ends[g2]

                    for node_g1 in range(start_g1, end_g1):
                        for node_g2 in range(start_g2, end_g2):
                            combined_edge_index.append([node_g1, node_g2])
                            combined_edge_index.append([node_g2, node_g1])
        
        # 转换为张量，并确保在正确的设备上
        combined_edge_index = torch.tensor(combined_edge_index, dtype=torch.long, device=self.device).t().contiguous()
        
        # 确保所有原始边索引都在同一设备上
        edge_indices = [edge_index1, edge_index2]
        for j in range(2):
            edge_indices[j] = edge_indices[j].to(self.device)
        
        # 合并原始边和新边
        combined_edge_index = torch.cat([
            edge_indices[0],
            edge_indices[1] + offsets[1],
            combined_edge_index
        ], dim=1)
        
        return combined_edge_index




