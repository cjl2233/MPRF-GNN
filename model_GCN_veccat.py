# 构造单图的网络
# CT、PET 模态的图数据在超图得到的结果处进行融合  out = torch.cat([out_ct, out_pt], dim=1)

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
    def __init__(self, channel, num_features):
        super(FinalModel, self).__init__()
        self.conv01 = GCNConv(num_features, channel)
        self.bn01 = torch.nn.BatchNorm1d(channel)
        self.pool1 = TopKPooling(channel, ratio=0.6)

        self.conv11 = GCNConv(channel, channel)
        self.bn11 = torch.nn.BatchNorm1d(channel)
        self.pool2 = TopKPooling(channel)

        self.conv21 = GCNConv(channel, channel)
        self.bn21 = torch.nn.BatchNorm1d(channel)
        self.pool3 = TopKPooling(channel)

        # 定义线性层
        self.lin1 = torch.nn.Linear(channel * 4, channel * 2)
        self.lin2 = torch.nn.Linear(channel * 2, channel)
        self.lin3 = torch.nn.Linear(channel, 1)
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


        out_ct = torch.cat([global_mean_pool(x_ct3, batch_ct), global_max_pool(x_ct3, batch_ct)], dim=1)
        out_pt = torch.cat([global_mean_pool(x_pt3, batch_pt), global_max_pool(x_pt3, batch_pt)], dim=1)
        
        out = torch.cat([out_ct, out_pt], dim=1)
   
        out = self.lin1(out)
        out = self.act1(out)
        out = self.lin2(out)
        out = self.act2(out)
        out = self.dropout(out)
        out = self.lin3(out).squeeze(1)  # 输出对数风险比，不需要归一化
        
        return out



