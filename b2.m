% =========================================================================
% 任务2 (改进版): 基于深度学习的源域故障诊断 (已修正)
% 作者: GitHub Copilot & wyx-xm
% 日期: 2025-09-22
% 功能:
% 1. 加载任务1提取的特征数据。
% 2. 设计一个一维卷积神经网络 (1D-CNN) 作为诊断模型。
% 3. 在源域数据上训练并评估CNN模型。
% 4. 保存训练好的模型和性能分析图。
% =========================================================================

%% 1. 配置与数据加载
clear; clc; close all;
rng(1); % 设置随机种子

% --- 配置 ---
feature_file_path = './output_features/comprehensive_features.csv';
output_path = './output_model_results/';
if ~exist(output_path, 'dir'), mkdir(output_path); end

train_ratio = 0.8; % 深度学习需要更多训练数据，使用 80/20 划分

% --- 加载数据 ---
disp('--- 正在加载任务1提取的特征数据 ---');
if ~exist(feature_file_path, 'file')
    error('特征文件 "%s" 未找到。请先运行任务1的代码。', feature_file_path);
end
full_data = readtable(feature_file_path, 'TextType', 'string');
disp('特征数据加载成功。');

%% 2. 数据准备 (修正为Cell数组格式)
disp('--- 准备源域数据并为CNN格式化 ---');
source_data = full_data(strcmp(full_data.domain, "Source"), :);
fprintf('筛选出 %d 个源域样本。\n', height(source_data));

feature_names = source_data.Properties.VariableNames(1:end-2);
X_source_raw = source_data{:, feature_names};
Y_source_cat = categorical(source_data.label);

% 数据标准化 (Z-score)
[X_source_raw, mu, sigma] = zscore(X_source_raw);

% 按类别分层划分
cv = cvpartition(Y_source_cat, 'HoldOut', 1 - train_ratio);
train_idx = training(cv);
test_idx = test(cv);

X_train = X_source_raw(train_idx, :);
Y_train = Y_source_cat(train_idx, :);
X_test = X_source_raw(test_idx, :);
Y_test = Y_source_cat(test_idx, :);

% =========================【代码修正处】=========================
% 将数据转换为CNN期望的Cell数组格式。每个Cell是一个 numFeatures x 1 的序列。
X_train_cell = cell(size(X_train, 1), 1);
for i = 1:size(X_train, 1)
    X_train_cell{i} = X_train(i, :)';
end

X_test_cell = cell(size(X_test, 1), 1);
for i = 1:size(X_test, 1)
    X_test_cell{i} = X_test(i, :)';
end
% ================================================================

num_classes = numel(categories(Y_train));
num_features = size(X_train, 2);

fprintf('数据集划分完毕: 训练集 %d, 测试集 %d\n', length(Y_train), length(Y_test));

%% 3. 构建 1D-CNN 模型
disp('--- 构建1D-CNN模型 ---');
layers = [
    sequenceInputLayer(num_features, 'Name', 'input')

    convolution1dLayer(3, 32, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    
    convolution1dLayer(3, 64, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    
    globalAveragePooling1dLayer('Name', 'gap')
    
    fullyConnectedLayer(num_classes, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

lgraph = layerGraph(layers);
plot(lgraph); % 显示网络结构

%% 4. 模型训练 (修正验证数据格式)
disp('--- 正在训练CNN模型 ---');
options = trainingOptions('adam', ...
    'InitialLearnRate', 0.001, ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 128, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {X_test_cell, Y_test}, ... % <---【修正处】
    'ValidationFrequency', 30, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

tic;
[net, trainInfo] = trainNetwork(X_train_cell, Y_train, lgraph, options); % <---【修正处】
train_time = toc;
fprintf('CNN模型训练完成，耗时: %.2f 秒。\n', train_time);

% 保存模型和标准化参数
save(fullfile(output_path, 'source_cnn_model.mat'), 'net', 'mu', 'sigma', 'trainInfo');

%% 5. 性能评估与可视化
disp('--- 评估模型性能并可视化 ---');
Y_pred = classify(net, X_test_cell); % <---【修正处】
accuracy = mean(Y_pred == Y_test);
fprintf('CNN模型在源域测试集上的最终准确率: %.4f %%\n', accuracy * 100);

% 绘制混淆矩阵
fig = figure('Position', [100, 100, 800, 600]);
cm = confusionchart(Y_test, Y_pred);
cm.Title = '源域CNN诊断混淆矩阵';
cm.RowSummary = 'row-normalized';
cm.FontName = 'Microsoft YaHei';
sgtitle('源域CNN诊断模型性能分析', 'FontSize', 16, 'FontWeight', 'bold');

% 保存图像
output_fig_path = fullfile(output_path, 'source_domain_cnn_diagnosis_cn.png');
saveas(fig, output_fig_path);
fprintf('性能分析图已保存至: %s\n', output_fig_path);