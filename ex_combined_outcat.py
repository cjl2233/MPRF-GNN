# 进行 20 次五折交叉验证，将五次的训练集预测得分集成训练 cox 模型
# 统计 20 次验证集的 C 指数情况，根据 20 次验证集的 C 指数的均值观察 PCA 的 K 值情况
# 在 20 次五折循环得到的 100 个 model 中根据验证集 C 指数和训练集 C 指数挑选出较好的 5 个 model，然后进行 cox、coxcli、ave,查看性能情况
# 实验的数据集参数：all、somecolumns1、somecolumns1、PCA k=5,10,15……

# 融合 CT、PET 模态，各自输入自己的模型，得到的预测值综合当做 cox 变量

# -*- coding:utf-8 -*-
import os,sys   # os提供了许多与操作系统交互的函数的模块，可以用来处理文件和目录等操作; sys这个模块提供了许多有关Python运行时环境的变量和函数，用于操作Python解释器
# Set The WorkSpace Path
datapath = '/home/fugui/FRGCN/'
sys.path.append(datapath)  # 将指定的路径 /home/fugui/FRGCN/ 添加到 Python 解释器的 sys.path 列表中。sys.path 是一个包含模块搜索路径的列表，Python 解释器会按照列表中的顺序搜索模块文件。通过将特定路径添加到 sys.path 中，你可以告诉 Python 解释器在搜索模块时也包括这个路径

import numpy as np      # 用于科学计算的一个核心库，提供了高性能的多维数组对象以及用于处理这些数组的工具
import pandas as pd     # 数据处理工具，提供了数据结构和数据分析工具，特别适用于处理结构化数据
import torch            # PyTorch是一个开源的深度学习框架，提供了张量计算以及构建深度神经网络的功能
from torch_geometric.loader import DataLoader   # 导入了PyTorch Geometric中的DataLoader，用于加载图数据
from torch.utils.data import Subset
import heapq            # 堆队列算法模块，提供了堆队列算法的实现
import matplotlib.pyplot as plt     # 用于绘制图表和数据可视化的库，pyplot是Matplotlib的一个子模块，用于创建图形界面
from utils import CoxLoss, cox_log_rank, draw_km, auc_cox, calculate_metrics, stratified_pi_bootstrap_metrics, stratified_bca_bootstrap_metrics  # 导入了一些自定义的工具函数，比如用于计算准确率、损失函数等工具函数
from lifelines import CoxPHFitter       # Lifelines是一个用于生存分析的Python库，提供了生存分析相关的工具
from lifelines.utils import concordance_index
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.datasets import load_regression_dataset
from lifelines.utils import k_fold_cross_validation
from lifelines.statistics import logrank_test
from lifelines.plotting import add_at_risk_counts
import matplotlib.pyplot as plt     # 用于绘制图表和数据可视化的库，pyplot是Matplotlib的一个子模块，用于创建图形界面
from matplotlib.ticker import MultipleLocator
from sklearn import preprocessing       # Scikit-learn是一个机器学习库，提供了许多常用的机器学习算法和工具
from sklearn.linear_model import LassoCV    # 一个用于Lasso回归的交叉验证模型
from sklearn.model_selection import KFold   # 用于交叉验证中的K折划分数据集
from sklearn.model_selection import train_test_split
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
import datetime
import time
import pickle
import concurrent.futures
import random
import seaborn as sns
from sklearn.utils import resample





# final cox 模型
def cox_model(time_observation, X_train, X_test, X_testsr, cli_train, cli_test, cli_testsr):
    train_coxdata = pd.concat([X_train, cli_train['PFS_time'], cli_train['PFS_status']], axis=1)
    test_coxdata = pd.concat([X_test, cli_test['PFS_time'], cli_test['PFS_status']], axis=1)
    testsr_coxdata = pd.concat([X_testsr, cli_testsr['PFS_time'], cli_testsr['PFS_status']], axis=1)

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_coxdata, 'PFS_time', event_col='PFS_status')
    # cph.print_summary()

    coxpred_train = cph.predict_partial_hazard(train_coxdata)
    coxpred_test = cph.predict_partial_hazard(test_coxdata)
    coxpred_testsr = cph.predict_partial_hazard(testsr_coxdata)

    cindex_train = cph.concordance_index_
    cindex_test = concordance_index(cli_test['PFS_time'], -coxpred_test, cli_test['PFS_status'])
    cindex_testsr = concordance_index(cli_testsr['PFS_time'], -coxpred_testsr, cli_testsr['PFS_status'])
    pvalue_train = cox_log_rank(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'])
    pvalue_test = cox_log_rank(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'])
    pvalue_testsr = cox_log_rank(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'])
    # cph.cindex_test = cindex_test

    # 计算两年 ROC 下的 auc、sens、spec、acc 指标
    train_rocmetrics = calculate_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_rocmetrics = calculate_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_rocmetrics = calculate_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    train_ci, _ = stratified_pi_bootstrap_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_ci, _ = stratified_pi_bootstrap_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_ci, _ = stratified_pi_bootstrap_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    return {
        'coxpred_train': coxpred_train, 'coxpred_test': coxpred_test, 'coxpred_testsr': coxpred_testsr,
        'cindex_train': cindex_train, 'cindex_test': cindex_test, 'cindex_testsr': cindex_testsr,
        'pvalue_train': pvalue_train, 'pvalue_test': pvalue_test, 'pvalue_testsr': pvalue_testsr,
        
        'auc_train': train_rocmetrics['AUC'], 'auc_test': test_rocmetrics['AUC'], 'auc_testsr': testsr_rocmetrics['AUC'],
        'sens_train': train_rocmetrics['Sensitivity'], 'sens_test': test_rocmetrics['Sensitivity'], 'sens_testsr': testsr_rocmetrics['Sensitivity'],
        'spec_train': train_rocmetrics['Specificity'], 'spec_test': test_rocmetrics['Specificity'], 'spec_testsr': testsr_rocmetrics['Specificity'],
        'acc_train': train_rocmetrics['Accuracy'], 'acc_test': test_rocmetrics['Accuracy'], 'acc_testsr': testsr_rocmetrics['Accuracy'],
        'pre_train': train_rocmetrics['Precision'], 'pre_test': test_rocmetrics['Precision'], 'pre_testsr': testsr_rocmetrics['Precision'],
        'f1_train': train_rocmetrics['F1_score'], 'f1_test': test_rocmetrics['F1_score'], 'f1_testsr': testsr_rocmetrics['F1_score'],

        'ci_cindex_train': train_ci['Cindex'], 'ci_cindex_test': test_ci['Cindex'], 'ci_cindex_testsr': testsr_ci['Cindex'], 
        'ci_auc_train': train_ci['AUC'], 'ci_auc_test': test_ci['AUC'], 'ci_auc_testsr': testsr_ci['AUC'], 
        'ci_sens_train': train_ci['Sensitivity'], 'ci_sens_test': test_ci['Sensitivity'], 'ci_sens_testsr': testsr_ci['Sensitivity'], 
        'ci_spec_train': train_ci['Specificity'], 'ci_spec_test': test_ci['Specificity'], 'ci_spec_testsr': testsr_ci['Specificity'], 
        'ci_acc_train': train_ci['Accuracy'], 'ci_acc_test': test_ci['Accuracy'], 'ci_acc_testsr': testsr_ci['Accuracy'],
        'ci_pre_train': train_ci['Precision'], 'ci_pre_test': test_ci['Precision'], 'ci_pre_testsr': testsr_ci['Precision'], 
        'ci_f1_train': train_ci['F1_score'], 'ci_f1_test': test_ci['F1_score'], 'ci_f1_testsr': testsr_ci['F1_score']
    }


# final cox + cli 模型
def cox_model_cli(time_observation, X_train, X_test, X_testsr, cli_train, cli_test, cli_testsr):
    train_coxdata = pd.concat([X_train, cli_train.iloc[:,[1,3,4,6]], cli_train['PFS_time'], cli_train['PFS_status']], axis=1)
    test_coxdata = pd.concat([X_test, cli_test.iloc[:,[1,3,4,6]], cli_test['PFS_time'], cli_test['PFS_status']], axis=1)
    testsr_coxdata = pd.concat([X_testsr, cli_testsr.iloc[:,[1,3,4,6]], cli_testsr['PFS_time'], cli_testsr['PFS_status']], axis=1)
    
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_coxdata, 'PFS_time', event_col='PFS_status')
    # cph.print_summary()
    
    coxpred_train = cph.predict_partial_hazard(train_coxdata)
    coxpred_test = cph.predict_partial_hazard(test_coxdata)
    coxpred_testsr = cph.predict_partial_hazard(testsr_coxdata)

    cindex_train = cph.concordance_index_
    cindex_test = concordance_index(cli_test['PFS_time'], -coxpred_test, cli_test['PFS_status'])
    cindex_testsr = concordance_index(cli_testsr['PFS_time'], -coxpred_testsr, cli_testsr['PFS_status'])
    pvalue_train = cox_log_rank(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'])
    pvalue_test = cox_log_rank(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'])
    pvalue_testsr = cox_log_rank(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'])

    # 计算两年 ROC 下的 auc、sens、spec、acc 指标
    train_rocmetrics = calculate_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_rocmetrics = calculate_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_rocmetrics = calculate_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    train_ci, _ = stratified_pi_bootstrap_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_ci, _ = stratified_pi_bootstrap_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_ci, _ = stratified_pi_bootstrap_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    return {
        'coxpred_train': coxpred_train, 'coxpred_test': coxpred_test, 'coxpred_testsr': coxpred_testsr,
        'cindex_train': cindex_train, 'cindex_test': cindex_test, 'cindex_testsr': cindex_testsr,
        'pvalue_train': pvalue_train, 'pvalue_test': pvalue_test, 'pvalue_testsr': pvalue_testsr,
        
        'auc_train': train_rocmetrics['AUC'], 'auc_test': test_rocmetrics['AUC'], 'auc_testsr': testsr_rocmetrics['AUC'],
        'sens_train': train_rocmetrics['Sensitivity'], 'sens_test': test_rocmetrics['Sensitivity'], 'sens_testsr': testsr_rocmetrics['Sensitivity'],
        'spec_train': train_rocmetrics['Specificity'], 'spec_test': test_rocmetrics['Specificity'], 'spec_testsr': testsr_rocmetrics['Specificity'],
        'acc_train': train_rocmetrics['Accuracy'], 'acc_test': test_rocmetrics['Accuracy'], 'acc_testsr': testsr_rocmetrics['Accuracy'],
        'pre_train': train_rocmetrics['Precision'], 'pre_test': test_rocmetrics['Precision'], 'pre_testsr': testsr_rocmetrics['Precision'],
        'f1_train': train_rocmetrics['F1_score'], 'f1_test': test_rocmetrics['F1_score'], 'f1_testsr': testsr_rocmetrics['F1_score'],

        'ci_cindex_train': train_ci['Cindex'], 'ci_cindex_test': test_ci['Cindex'], 'ci_cindex_testsr': testsr_ci['Cindex'], 
        'ci_auc_train': train_ci['AUC'], 'ci_auc_test': test_ci['AUC'], 'ci_auc_testsr': testsr_ci['AUC'], 
        'ci_sens_train': train_ci['Sensitivity'], 'ci_sens_test': test_ci['Sensitivity'], 'ci_sens_testsr': testsr_ci['Sensitivity'], 
        'ci_spec_train': train_ci['Specificity'], 'ci_spec_test': test_ci['Specificity'], 'ci_spec_testsr': testsr_ci['Specificity'], 
        'ci_acc_train': train_ci['Accuracy'], 'ci_acc_test': test_ci['Accuracy'], 'ci_acc_testsr': testsr_ci['Accuracy'],
        'ci_pre_train': train_ci['Precision'], 'ci_pre_test': test_ci['Precision'], 'ci_pre_testsr': testsr_ci['Precision'], 
        'ci_f1_train': train_ci['F1_score'], 'ci_f1_test': test_ci['F1_score'], 'ci_f1_testsr': testsr_ci['F1_score']
    }


# 普通 mergecox 模型
def cox_mergemodel(time_observation, X_train_ct, X_test_ct, X_testsr_ct, X_train_pt, X_test_pt, X_testsr_pt, cli_train, cli_test, cli_testsr):
    train_coxdata = pd.concat([X_train_ct, X_train_pt, cli_train['PFS_time'], cli_train['PFS_status']], axis=1)
    test_coxdata = pd.concat([X_test_ct, X_test_pt, cli_test['PFS_time'], cli_test['PFS_status']], axis=1)
    testsr_coxdata = pd.concat([X_testsr_ct, X_testsr_pt, cli_testsr['PFS_time'], cli_testsr['PFS_status']], axis=1)
    
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_coxdata, 'PFS_time', event_col='PFS_status')
    # cph.print_summary()

    coxpred_train = cph.predict_partial_hazard(train_coxdata)
    coxpred_test = cph.predict_partial_hazard(test_coxdata)
    coxpred_testsr = cph.predict_partial_hazard(testsr_coxdata)

    cindex_train = cph.concordance_index_
    cindex_test = concordance_index(cli_test['PFS_time'], -coxpred_test, cli_test['PFS_status'])
    cindex_testsr = concordance_index(cli_testsr['PFS_time'], -coxpred_testsr, cli_testsr['PFS_status'])
    pvalue_train = cox_log_rank(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'])
    pvalue_test = cox_log_rank(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'])
    pvalue_testsr = cox_log_rank(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'])
    # cph.cindex_test = cindex_test
    
    # 计算两年 ROC 下的 auc、sens、spec、acc 指标
    train_rocmetrics = calculate_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_rocmetrics = calculate_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_rocmetrics = calculate_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    train_ci, _ = stratified_pi_bootstrap_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_ci, _ = stratified_pi_bootstrap_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_ci, _ = stratified_pi_bootstrap_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    return {
        'coxpred_train': coxpred_train, 'coxpred_test': coxpred_test, 'coxpred_testsr': coxpred_testsr,
        'cindex_train': cindex_train, 'cindex_test': cindex_test, 'cindex_testsr': cindex_testsr,
        'pvalue_train': pvalue_train, 'pvalue_test': pvalue_test, 'pvalue_testsr': pvalue_testsr,
        
        'auc_train': train_rocmetrics['AUC'], 'auc_test': test_rocmetrics['AUC'], 'auc_testsr': testsr_rocmetrics['AUC'],
        'sens_train': train_rocmetrics['Sensitivity'], 'sens_test': test_rocmetrics['Sensitivity'], 'sens_testsr': testsr_rocmetrics['Sensitivity'],
        'spec_train': train_rocmetrics['Specificity'], 'spec_test': test_rocmetrics['Specificity'], 'spec_testsr': testsr_rocmetrics['Specificity'],
        'acc_train': train_rocmetrics['Accuracy'], 'acc_test': test_rocmetrics['Accuracy'], 'acc_testsr': testsr_rocmetrics['Accuracy'],
        'pre_train': train_rocmetrics['Precision'], 'pre_test': test_rocmetrics['Precision'], 'pre_testsr': testsr_rocmetrics['Precision'],
        'f1_train': train_rocmetrics['F1_score'], 'f1_test': test_rocmetrics['F1_score'], 'f1_testsr': testsr_rocmetrics['F1_score'],

        'ci_cindex_train': train_ci['Cindex'], 'ci_cindex_test': test_ci['Cindex'], 'ci_cindex_testsr': testsr_ci['Cindex'], 
        'ci_auc_train': train_ci['AUC'], 'ci_auc_test': test_ci['AUC'], 'ci_auc_testsr': testsr_ci['AUC'], 
        'ci_sens_train': train_ci['Sensitivity'], 'ci_sens_test': test_ci['Sensitivity'], 'ci_sens_testsr': testsr_ci['Sensitivity'], 
        'ci_spec_train': train_ci['Specificity'], 'ci_spec_test': test_ci['Specificity'], 'ci_spec_testsr': testsr_ci['Specificity'], 
        'ci_acc_train': train_ci['Accuracy'], 'ci_acc_test': test_ci['Accuracy'], 'ci_acc_testsr': testsr_ci['Accuracy'],
        'ci_pre_train': train_ci['Precision'], 'ci_pre_test': test_ci['Precision'], 'ci_pre_testsr': testsr_ci['Precision'], 
        'ci_f1_train': train_ci['F1_score'], 'ci_f1_test': test_ci['F1_score'], 'ci_f1_testsr': testsr_ci['F1_score']
    }


# 普通 mergecox + cli 模型
def cox_mergemodel_cli(time_observation, X_train_ct, X_test_ct, X_testsr_ct, X_train_pt, X_test_pt, X_testsr_pt, cli_train, cli_test, cli_testsr):
    train_coxdata = pd.concat([X_train_ct, X_train_pt, cli_train.iloc[:,[1,3,4,6]], cli_train['PFS_time'], cli_train['PFS_status']], axis=1)
    test_coxdata = pd.concat([X_test_ct, X_test_pt, cli_test.iloc[:,[1,3,4,6]], cli_test['PFS_time'], cli_test['PFS_status']], axis=1)
    testsr_coxdata = pd.concat([X_testsr_ct, X_testsr_pt, cli_testsr.iloc[:,[1,3,4,6]], cli_testsr['PFS_time'], cli_testsr['PFS_status']], axis=1)
    
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_coxdata, 'PFS_time', event_col='PFS_status')
    # cph.print_summary()
    
    coxpred_train = cph.predict_partial_hazard(train_coxdata)
    coxpred_test = cph.predict_partial_hazard(test_coxdata)
    coxpred_testsr = cph.predict_partial_hazard(testsr_coxdata)

    cindex_train = cph.concordance_index_
    cindex_test = concordance_index(cli_test['PFS_time'], -coxpred_test, cli_test['PFS_status'])
    cindex_testsr = concordance_index(cli_testsr['PFS_time'], -coxpred_testsr, cli_testsr['PFS_status'])
    pvalue_train = cox_log_rank(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'])
    pvalue_test = cox_log_rank(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'])
    pvalue_testsr = cox_log_rank(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'])
    
    # 计算两年 ROC 下的 auc、sens、spec、acc 指标
    train_rocmetrics = calculate_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_rocmetrics = calculate_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_rocmetrics = calculate_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    train_ci, _ = stratified_pi_bootstrap_metrics(coxpred_train, cli_train['PFS_status'], cli_train['PFS_time'], time_observation)
    test_ci, _ = stratified_pi_bootstrap_metrics(coxpred_test, cli_test['PFS_status'], cli_test['PFS_time'], time_observation)
    testsr_ci, _ = stratified_pi_bootstrap_metrics(coxpred_testsr, cli_testsr['PFS_status'], cli_testsr['PFS_time'], time_observation)
    
    return {
        'coxpred_train': coxpred_train, 'coxpred_test': coxpred_test, 'coxpred_testsr': coxpred_testsr,
        'cindex_train': cindex_train, 'cindex_test': cindex_test, 'cindex_testsr': cindex_testsr,
        'pvalue_train': pvalue_train, 'pvalue_test': pvalue_test, 'pvalue_testsr': pvalue_testsr,
        
        'auc_train': train_rocmetrics['AUC'], 'auc_test': test_rocmetrics['AUC'], 'auc_testsr': testsr_rocmetrics['AUC'],
        'sens_train': train_rocmetrics['Sensitivity'], 'sens_test': test_rocmetrics['Sensitivity'], 'sens_testsr': testsr_rocmetrics['Sensitivity'],
        'spec_train': train_rocmetrics['Specificity'], 'spec_test': test_rocmetrics['Specificity'], 'spec_testsr': testsr_rocmetrics['Specificity'],
        'acc_train': train_rocmetrics['Accuracy'], 'acc_test': test_rocmetrics['Accuracy'], 'acc_testsr': testsr_rocmetrics['Accuracy'],
        'pre_train': train_rocmetrics['Precision'], 'pre_test': test_rocmetrics['Precision'], 'pre_testsr': testsr_rocmetrics['Precision'],
        'f1_train': train_rocmetrics['F1_score'], 'f1_test': test_rocmetrics['F1_score'], 'f1_testsr': testsr_rocmetrics['F1_score'],

        'ci_cindex_train': train_ci['Cindex'], 'ci_cindex_test': test_ci['Cindex'], 'ci_cindex_testsr': testsr_ci['Cindex'], 
        'ci_auc_train': train_ci['AUC'], 'ci_auc_test': test_ci['AUC'], 'ci_auc_testsr': testsr_ci['AUC'], 
        'ci_sens_train': train_ci['Sensitivity'], 'ci_sens_test': test_ci['Sensitivity'], 'ci_sens_testsr': testsr_ci['Sensitivity'], 
        'ci_spec_train': train_ci['Specificity'], 'ci_spec_test': test_ci['Specificity'], 'ci_spec_testsr': testsr_ci['Specificity'], 
        'ci_acc_train': train_ci['Accuracy'], 'ci_acc_test': test_ci['Accuracy'], 'ci_acc_testsr': testsr_ci['Accuracy'],
        'ci_pre_train': train_ci['Precision'], 'ci_pre_test': test_ci['Precision'], 'ci_pre_testsr': testsr_ci['Precision'], 
        'ci_f1_train': train_ci['F1_score'], 'ci_f1_test': test_ci['F1_score'], 'ci_f1_testsr': testsr_ci['F1_score']
    }




# 定义数据路径
my_channel = 128            # 模型通道数
my_time_observation = 2     # 计算 ROC 相关指标时候，计算多长时间依赖的指标，单位年
model_list = ['GCN', 'GRes', 'GAT']


# PCA 的数据类型名称 + allColumns/someColumns1/someColumns2
my_datasetType_list = ["allColumns", "pcaColumns_10", "pcaColumns_20", "pcaColumns_30", "pcaColumns_40", "pcaColumns_50", 
                        "pcaColumns_60", "pcaColumns_70", "pcaColumns_80", "pcaColumns_90", "pcaColumns_100"]


# 加载临床文件
cli_train = pd.read_excel(os.path.join(datapath, "new_cli_feas", "HN_Clin_train.xlsx"))
cli_test = pd.read_excel(os.path.join(datapath, "new_cli_feas", "HN_Clin_test.xlsx"))
cli_testsr = pd.read_excel(os.path.join(datapath, "new_cli_feas", "HN_Clin_testsr.xlsx"))


# 获取当前日期
print(f"程序开始运行！此时时间为：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


#  主函数从此开始
if __name__ == '__main__': 

    for my_model in model_list:

        datapath_ct = os.path.join(datapath, "final_results", f"result_{my_model}_CT_128_BN")
        datapath_pt = os.path.join(datapath, "final_results", f"result_{my_model}_PT_128_BN")


        # 所有参数的所有结果信息
        # ct_pred_path = os.path.join(datapath_ct, "new_result", "pred")
        ct_pred_path = os.path.join(datapath_ct, "new_result_vac", "pred")
        # pt_pred_path = os.path.join(datapath_pt, "new_result", "pred")
        pt_pred_path = os.path.join(datapath_pt, "new_result_vac", "pred")


        # 最终的xlsx结果文件名字
        result_filename = f'vacvac_{my_model}.xlsx'


        savepath = os.path.join(datapath, "final_results", "final_results_combined_outcat")
        # 创建当前数据集详细结果的存储路径
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        # 最终最好的五个模型的集成结果
        final_reuslt_cox_df = pd.DataFrame()
        final_reuslt_coxcli_df = pd.DataFrame()


        for ct_datasetType in my_datasetType_list:
            # 读取 CT 的 Excel 文件中的三个工作表
            pred_fea_ct_train = pd.read_excel(os.path.join(ct_pred_path, ct_datasetType + "_predictions_top5.xlsx"), sheet_name='train')
            pred_fea_ct_test = pd.read_excel(os.path.join(ct_pred_path, ct_datasetType + "_predictions_top5.xlsx"), sheet_name='test')
            pred_fea_ct_testsr = pd.read_excel(os.path.join(ct_pred_path, ct_datasetType + "_predictions_top5.xlsx"), sheet_name='testsr')
            cox_ct = cox_model(my_time_observation, pred_fea_ct_train, pred_fea_ct_test, pred_fea_ct_testsr, cli_train, cli_test, cli_testsr)

            for pt_datasetType in my_datasetType_list:
                print(f"现在正在处理 {ct_datasetType} - {pt_datasetType} ！")

                # 读取 PT 的 Excel 文件中的三个工作表
                pred_fea_pt_train = pd.read_excel(os.path.join(pt_pred_path, pt_datasetType + "_predictions_top5.xlsx"), sheet_name='train')
                pred_fea_pt_test = pd.read_excel(os.path.join(pt_pred_path, pt_datasetType + "_predictions_top5.xlsx"), sheet_name='test')
                pred_fea_pt_testsr = pd.read_excel(os.path.join(pt_pred_path, pt_datasetType + "_predictions_top5.xlsx"), sheet_name='testsr')
                
                cox_pt = cox_model(my_time_observation, pred_fea_pt_train, pred_fea_pt_test, pred_fea_pt_testsr, cli_train, cli_test, cli_testsr)

                final_cox = cox_mergemodel(my_time_observation, cox_ct['coxpred_train'], cox_ct['coxpred_test'], cox_ct['coxpred_testsr'], cox_pt['coxpred_train'], cox_pt['coxpred_test'], cox_pt['coxpred_testsr'], cli_train, cli_test, cli_testsr)
                final_coxcli = cox_mergemodel_cli(my_time_observation, cox_ct['coxpred_train'], cox_ct['coxpred_test'], cox_ct['coxpred_testsr'], cox_pt['coxpred_train'], cox_pt['coxpred_test'], cox_pt['coxpred_testsr'], cli_train, cli_test, cli_testsr)
        
                final_cox_df = pd.DataFrame({'ct_datasetType - pt_datasetType': [f"CT_{ct_datasetType} - PT_{pt_datasetType}"],
                                            'train_cindex': [f"{final_cox['cindex_train']}\n({final_cox['ci_cindex_train'][0]} - {final_cox['ci_cindex_train'][1]})"], 
                                            'test_cindex': [f"{final_cox['cindex_test']}\n({final_cox['ci_cindex_test'][0]} - {final_cox['ci_cindex_test'][1]})"], 
                                            'testsr_cindex': [f"{final_cox['cindex_testsr']}\n({final_cox['ci_cindex_testsr'][0]} - {final_cox['ci_cindex_testsr'][1]})"], 
                                            'train_pvalue': [final_cox['pvalue_train']], 'test_pvalue': [final_cox['pvalue_test']], 'testsr_pvalue': [final_cox['pvalue_testsr']], 
                                            'train_auc': [f"{final_cox['auc_train']}\n({final_cox['ci_auc_train'][0]} - {final_cox['ci_auc_train'][1]})"], 
                                            'test_auc': [f"{final_cox['auc_test']}\n({final_cox['ci_auc_test'][0]} - {final_cox['ci_auc_test'][1]})"], 
                                            'testsr_auc': [f"{final_cox['auc_testsr']}\n({final_cox['ci_auc_testsr'][0]} - {final_cox['ci_auc_testsr'][1]})"], 
                                            'train_sens': [f"{final_cox['sens_train']}\n({final_cox['ci_sens_train'][0]} - {final_cox['ci_sens_train'][1]})"], 
                                            'test_sens': [f"{final_cox['sens_test']}\n({final_cox['ci_sens_test'][0]} - {final_cox['ci_sens_test'][1]})"], 
                                            'testsr_sens': [f"{final_cox['sens_testsr']}\n({final_cox['ci_sens_testsr'][0]} - {final_cox['ci_sens_testsr'][1]})"], 
                                            'train_spec': [f"{final_cox['spec_train']}\n({final_cox['ci_spec_train'][0]} - {final_cox['ci_spec_train'][1]})"], 
                                            'test_spec': [f"{final_cox['spec_test']}\n({final_cox['ci_spec_test'][0]} - {final_cox['ci_spec_test'][1]})"], 
                                            'testsr_spec': [f"{final_cox['spec_testsr']}\n({final_cox['ci_spec_testsr'][0]} - {final_cox['ci_spec_testsr'][1]})"], 
                                            'train_acc': [f"{final_cox['acc_train']}\n({final_cox['ci_acc_train'][0]} - {final_cox['ci_acc_train'][1]})"], 
                                            'test_acc': [f"{final_cox['acc_test']}\n({final_cox['ci_acc_test'][0]} - {final_cox['ci_acc_test'][1]})"], 
                                            'testsr_acc': [f"{final_cox['acc_testsr']}\n({final_cox['ci_acc_testsr'][0]} - {final_cox['ci_acc_testsr'][1]})"], 
                                            'train_pre': [f"{final_cox['pre_train']}\n({final_cox['ci_pre_train'][0]} - {final_cox['ci_pre_train'][1]})"], 
                                            'test_pre': [f"{final_cox['pre_test']}\n({final_cox['ci_pre_test'][0]} - {final_cox['ci_pre_test'][1]})"], 
                                            'testsr_pre': [f"{final_cox['pre_testsr']}\n({final_cox['ci_pre_testsr'][0]} - {final_cox['ci_pre_testsr'][1]})"], 
                                            'train_f1': [f"{final_cox['f1_train']}\n({final_cox['ci_f1_train'][0]} - {final_cox['ci_f1_train'][1]})"], 
                                            'test_f1': [f"{final_cox['f1_test']}\n({final_cox['ci_f1_test'][0]} - {final_cox['ci_f1_test'][1]})"], 
                                            'testsr_f1': [f"{final_cox['f1_testsr']}\n({final_cox['ci_f1_testsr'][0]} - {final_cox['ci_f1_testsr'][1]})"]
                                            })
        
                final_coxcli_df = pd.DataFrame({'ct_datasetType - pt_datasetType': [f"CT_{ct_datasetType} - PT_{pt_datasetType}"],
                                            'train_cindex': [f"{final_coxcli['cindex_train']}\n({final_coxcli['ci_cindex_train'][0]} - {final_coxcli['ci_cindex_train'][1]})"], 
                                            'test_cindex': [f"{final_coxcli['cindex_test']}\n({final_coxcli['ci_cindex_test'][0]} - {final_coxcli['ci_cindex_test'][1]})"], 
                                            'testsr_cindex': [f"{final_coxcli['cindex_testsr']}\n({final_coxcli['ci_cindex_testsr'][0]} - {final_coxcli['ci_cindex_testsr'][1]})"], 
                                            'train_pvalue': [final_coxcli['pvalue_train']], 'test_pvalue': [final_coxcli['pvalue_test']], 'testsr_pvalue': [final_coxcli['pvalue_testsr']], 
                                            'train_auc': [f"{final_coxcli['auc_train']}\n({final_coxcli['ci_auc_train'][0]} - {final_coxcli['ci_auc_train'][1]})"], 
                                            'test_auc': [f"{final_coxcli['auc_test']}\n({final_coxcli['ci_auc_test'][0]} - {final_coxcli['ci_auc_test'][1]})"], 
                                            'testsr_auc': [f"{final_coxcli['auc_testsr']}\n({final_coxcli['ci_auc_testsr'][0]} - {final_coxcli['ci_auc_testsr'][1]})"], 
                                            'train_sens': [f"{final_coxcli['sens_train']}\n({final_coxcli['ci_sens_train'][0]} - {final_coxcli['ci_sens_train'][1]})"], 
                                            'test_sens': [f"{final_coxcli['sens_test']}\n({final_coxcli['ci_sens_test'][0]} - {final_coxcli['ci_sens_test'][1]})"], 
                                            'testsr_sens': [f"{final_coxcli['sens_testsr']}\n({final_coxcli['ci_sens_testsr'][0]} - {final_coxcli['ci_sens_testsr'][1]})"], 
                                            'train_spec': [f"{final_coxcli['spec_train']}\n({final_coxcli['ci_spec_train'][0]} - {final_coxcli['ci_spec_train'][1]})"], 
                                            'test_spec': [f"{final_coxcli['spec_test']}\n({final_coxcli['ci_spec_test'][0]} - {final_coxcli['ci_spec_test'][1]})"], 
                                            'testsr_spec': [f"{final_coxcli['spec_testsr']}\n({final_coxcli['ci_spec_testsr'][0]} - {final_coxcli['ci_spec_testsr'][1]})"], 
                                            'train_acc': [f"{final_coxcli['acc_train']}\n({final_coxcli['ci_acc_train'][0]} - {final_coxcli['ci_acc_train'][1]})"], 
                                            'test_acc': [f"{final_coxcli['acc_test']}\n({final_coxcli['ci_acc_test'][0]} - {final_coxcli['ci_acc_test'][1]})"], 
                                            'testsr_acc': [f"{final_coxcli['acc_testsr']}\n({final_coxcli['ci_acc_testsr'][0]} - {final_coxcli['ci_acc_testsr'][1]})"], 
                                            'train_pre': [f"{final_coxcli['pre_train']}\n({final_coxcli['ci_pre_train'][0]} - {final_coxcli['ci_pre_train'][1]})"], 
                                            'test_pre': [f"{final_coxcli['pre_test']}\n({final_coxcli['ci_pre_test'][0]} - {final_coxcli['ci_pre_test'][1]})"], 
                                            'testsr_pre': [f"{final_coxcli['pre_testsr']}\n({final_coxcli['ci_pre_testsr'][0]} - {final_coxcli['ci_pre_testsr'][1]})"], 
                                            'train_f1': [f"{final_coxcli['f1_train']}\n({final_coxcli['ci_f1_train'][0]} - {final_coxcli['ci_f1_train'][1]})"], 
                                            'test_f1': [f"{final_coxcli['f1_test']}\n({final_coxcli['ci_f1_test'][0]} - {final_coxcli['ci_f1_test'][1]})"], 
                                            'testsr_f1': [f"{final_coxcli['f1_testsr']}\n({final_coxcli['ci_f1_testsr'][0]} - {final_coxcli['ci_f1_testsr'][1]})"]
                                            })

            
                final_reuslt_cox_df = pd.concat([final_reuslt_cox_df, final_cox_df], ignore_index=True)
                final_reuslt_coxcli_df = pd.concat([final_reuslt_coxcli_df, final_coxcli_df], ignore_index=True)


        # 复制 final_reuslt_df
        final_reuslt_cox_df_sorted = final_reuslt_cox_df.copy()
        # 对复制后的数据框按 testsr_cindex 列的值进行排序
        final_reuslt_cox_df_sorted = final_reuslt_cox_df_sorted.sort_values(by='testsr_cindex', ascending=False)

        # 复制 final_reuslt_df
        final_reuslt_coxcli_df_sorted = final_reuslt_coxcli_df.copy()
        # 对复制后的数据框按 testsr_cindex 列的值进行排序
        final_reuslt_coxcli_df_sorted = final_reuslt_coxcli_df_sorted.sort_values(by='testsr_cindex', ascending=False)

        # 创建 ExcelWriter 对象，指定文件路径
        with pd.ExcelWriter(os.path.join(savepath, result_filename), engine='openpyxl') as writer:
            # 将原始数据写入前两个工作表
            final_reuslt_cox_df.to_excel(writer, sheet_name='cox_Original', index=False)
            final_reuslt_coxcli_df.to_excel(writer, sheet_name='coxcli_Original', index=False)

            # 将排序后的数据写入后两个工作表
            final_reuslt_cox_df_sorted.to_excel(writer, sheet_name='cox_Sorted', index=False)
            final_reuslt_coxcli_df_sorted.to_excel(writer, sheet_name='coxcli_Sorted', index=False)


# 获取当前日期
print(f"程序结束运行！此时时间为：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")









