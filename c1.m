% =========================================================================
% 任务3: 基于Deep CORAL的迁移学习目标域诊断 (最终修正版 V2)
% 作者: GitHub Copilot & wyx-xm
% 日期: 2025-09-22
% 功能:
% 1. 加载任务1的特征数据和任务2训练好的源域CNN模型。
% 2. 构建一个支持CORAL损失的深度学习模型。
% 3. 使用源域(有标签)和目标域(无标签)数据共同训练迁移模型。
% 4. 对齐两个域的特征分布，并预测目标域数据的标签。
% 5. 通过t-SNE可视化展示迁移前后的特征分布变化，并保存预测结果。
% =========================================================================

%% 1. 配置与数据加载
clear; clc; close all;
rng(1); % 设置随机种子以保证结果可复现

% --- 配置参数 ---
feature_file_path = './output_features/comprehensive_features.csv';
source_model_path = './output_model_results/source_cnn_model.mat';
output_path = './output_model_results/';

coral_lambda = 1;       % CORAL损失的权重超参数 (关键，可调整)
coral_layer = 'gap';    % 计算CORAL损失的层 (通常是分类层前的一层)
num_epochs = 15;        % 迁移训练的Epoch数
mini_batch_size = 64;   % 批大小
learn_rate = 0.0001;    % 迁移学习使用较小的学习率进行微调

% --- 加载数据和预训练模型 ---
disp('--- 正在加载任务1的特征数据与任务2的预训练模型 ---');
if ~exist(feature_file_path, 'file') || ~exist(source_model_path, 'file')
    error('关键文件未找到！请确保任务1的特征文件和任务2的源域模型文件都已正确生成。');
end
full_data = readtable(feature_file_path, 'TextType', 'string');
load(source_model_path, 'net', 'mu', 'sigma');
source_net = net; % 重命名以免混淆
disp('数据与模型加载成功。');
disp(' ');

%% 2. 准备源域和目标域数据 (格式化为Cell数组)
disp('--- 正在准备源域与目标域数据 ---');
source_data = full_data(strcmp(full_data.domain, "Source"), :);
X_source_raw = source_data{:, 1:end-2};
Y_source_cat = categorical(source_data.label);
X_source = (X_source_raw - mu) ./ sigma; 

target_data = full_data(strcmp(full_data.domain, "Target"), :);
X_target_raw = target_data{:, 1:end-2};
X_target = (X_target_raw - mu) ./ sigma;

X_source_cell = cell(size(X_source, 1), 1);
for i = 1:size(X_source, 1), X_source_cell{i} = X_source(i, :)'; end

X_target_cell = cell(size(X_target, 1), 1);
for i = 1:size(X_target, 1), X_target_cell{i} = X_target(i, :)'; end

fprintf('数据准备完毕：源域样本数: %d, 目标域样本数: %d\n', size(X_source, 1), size(X_target, 1));
disp(' ');

%% 3. 可视化迁移前的特征分布
disp('--- 正在通过t-SNE可视化迁移前的特征分布 ---');
source_features_before = activations(source_net, X_source_cell, coral_layer, 'OutputAs', 'rows');
target_features_before = activations(source_net, X_target_cell, coral_layer, 'OutputAs', 'rows');

combined_features_before = [source_features_before; target_features_before];
combined_labels_before = [string(Y_source_cat); repmat("Target_Domain", size(target_features_before,1), 1)];
tsne_before = tsne(combined_features_before, 'NumDimensions', 2, 'Perplexity', 30, 'Algorithm', 'barneshut');
disp('t-SNE降维完成。');
disp(' ');

%% 4. 构建与训练Deep CORAL迁移模型
disp('--- 正在构建并训练Deep CORAL迁移模型 ---');
lgraph = layerGraph(source_net);
lgraph = removeLayers(lgraph, {'softmax', 'output'});
dlnet = dlnetwork(lgraph); 

avg_grad = []; avg_sq_grad = [];

figure;
title_str = sprintf('Deep CORAL 训练损失 (λ = %.2f)', coral_lambda);
title(title_str);
xlabel('迭代次数'); ylabel('总损失'); grid on;
loss_history_line = animatedline;

iteration = 0;
for epoch = 1:num_epochs
    rand_idx_s = randperm(size(X_source, 1));
    rand_idx_t = randperm(size(X_target, 1));
    
    fprintf('开始 Epoch %d / %d ...\n', epoch, num_epochs);
    
    num_iterations_per_epoch = floor(size(X_source,1) / mini_batch_size);
    for i = 1:num_iterations_per_epoch
        iteration = iteration + 1;
        
        start_idx_s = (i-1)*mini_batch_size + 1; end_idx_s = i*mini_batch_size;
        batch_idx_s = rand_idx_s(start_idx_s:end_idx_s);
        
        start_idx_t = mod((i-1)*mini_batch_size, size(X_target,1)) + 1;
        end_idx_t = start_idx_t + mini_batch_size - 1;
        if end_idx_t > size(X_target,1)
             batch_idx_t = rand_idx_t([start_idx_t:end, 1:(end_idx_t-size(X_target,1))]);
        else
             batch_idx_t = rand_idx_t(start_idx_t:end_idx_t);
        end

        X_batch_s = X_source_cell(batch_idx_s);
        Y_batch_s = Y_source_cat(batch_idx_s);
        X_batch_t = X_target_cell(batch_idx_t);

        [grads, total_loss] = dlfeval(@modelGradients, dlnet, X_batch_s, Y_batch_s, X_batch_t, coral_lambda, coral_layer);
        
        [dlnet.Learnables, avg_grad, avg_sq_grad] = adamupdate(dlnet.Learnables, grads, avg_grad, avg_sq_grad, iteration, learn_rate);
        
        current_loss = double(gather(extractdata(total_loss)));
        addpoints(loss_history_line, iteration, current_loss);
        drawnow limitrate;
    end
end
disp('迁移模型训练完成。');
disp(' ');

num_classes = numel(categories(Y_source_cat));
lgraph = layerGraph(dlnet); 
final_layers = [
    softmaxLayer('Name', 'softmax_new')
    classificationLayer('Name', 'output_new')];
lgraph = addLayers(lgraph, final_layers);
lgraph = connectLayers(lgraph, 'fc', 'softmax_new');

transfer_net = assembleNetwork(lgraph);
save(fullfile(output_path, 'transfer_coral_model.mat'), 'transfer_net');

%% 5. 迁移结果评估与可视化
disp('--- 正在评估与可视化迁移结果 ---');
target_pred_labels = classify(transfer_net, X_target_cell);

dlnet_final = dlnet;

source_data_mat = cat(2, X_source_cell{:});
source_data_reshaped = reshape(source_data_mat, [size(source_data_mat,1), size(source_data_mat,2), 1]);
X_source_dl = dlarray(source_data_reshaped, 'CBT');

target_data_mat = cat(2, X_target_cell{:});
target_data_reshaped = reshape(target_data_mat, [size(target_data_mat,1), size(target_data_mat,2), 1]);
X_target_dl = dlarray(target_data_reshaped, 'CBT');

[~, source_features_after] = forward(dlnet_final, X_source_dl, 'Outputs', {dlnet_final.OutputNames{1}, coral_layer});
[~, target_features_after] = forward(dlnet_final, X_target_dl, 'Outputs', {dlnet_final.OutputNames{1}, coral_layer});

source_features_after = extractdata(squeeze(source_features_after))';
target_features_after = extractdata(squeeze(target_features_after))';

combined_features_after = [source_features_after; target_features_after];
tsne_after = tsne(combined_features_after, 'NumDimensions', 2, 'Perplexity', 30, 'Algorithm', 'barneshut');

fig = figure('Position', [100, 100, 1400, 600]);
subplot(1, 2, 1);
gscatter(tsne_before(:,1), tsne_before(:,2), combined_labels_before, 'rb', '..', 8);
title('迁移前 t-SNE 特征分布');
xlabel('t-SNE 维度 1'); ylabel('t-SNE 维度 2');
legend('源域数据', '目标域数据'); grid on; set(gca, 'FontName', 'Microsoft YaHei'); axis tight;

subplot(1, 2, 2);
gscatter(tsne_after(:,1), tsne_after(:,2), combined_labels_before, 'rb', '..', 8);
title('迁移后 t-SNE 特征分布');
xlabel('t-SNE 维度 1'); ylabel('t-SNE 维度 2');
legend('源域数据', '目标域数据'); grid on; set(gca, 'FontName', 'Microsoft YaHei'); axis tight;

sgtitle('Deep CORAL 迁移学习效果对比分析', 'FontSize', 16, 'FontWeight', 'bold');
output_fig_path = fullfile(output_path, 'transfer_learning_coral_comparison.png');
saveas(fig, output_fig_path);
fprintf('迁移效果对比图已保存至: %s\n', output_fig_path);
disp(' ');

%% 6. 输出目标域预测结果
disp('--- 目标域数据预测标签 ---');
target_results = table((1:length(target_pred_labels))', target_pred_labels, 'VariableNames', {'Sample_Index', 'Predicted_Label'});
disp('前20条预测结果:');
disp(head(target_results, 20));

output_csv_path = fullfile(output_path, 'target_domain_predictions.csv');
writetable(target_results, output_csv_path);
fprintf('目标域全部 %d 条样本的预测标签已保存至: %s\n', height(target_results), output_csv_path);
disp(' ');
disp('======================= 任务3 执行完毕 =======================');


%% --------------------------- 辅助函数部分 (最终修正版 V2) ---------------------------
function [gradients, total_loss] = modelGradients(dlnet, X_s_cell, Y_s, X_t_cell, lambda, coral_layer)
    source_mat = cat(2, X_s_cell{:});
    target_mat = cat(2, X_t_cell{:});
    source_reshaped = reshape(source_mat, [size(source_mat,1), size(source_mat,2), 1]);
    target_reshaped = reshape(target_mat, [size(target_mat,1), size(target_mat,2), 1]);
    X_s = dlarray(source_reshaped, 'CBT');
    X_t = dlarray(target_reshaped, 'CBT');
    
    [Y_pred_s, features_s] = forwardSingle(dlnet, X_s, coral_layer);
    loss_classification = crossentropy(Y_pred_s, onehotencode(Y_s', 1));
    
    [~, features_t] = forwardSingle(dlnet, X_t, coral_layer);

    loss_coral = coralLoss(features_s, features_t);
    total_loss = loss_classification + lambda * loss_coral;
    gradients = dlgradient(total_loss, dlnet.Learnables);
end

function [dlY, features] = forwardSingle(dlnet, dlX, feature_layer)
    [dlY, features] = forward(dlnet, dlX, 'Outputs', {dlnet.OutputNames{1}, feature_layer});
end

% =========================【代码修正处】=========================
function loss = coralLoss(source_features, target_features)
    % 在进行数学运算前，使用 extractdata 将 dlarray 转换为普通矩阵
    % squeeze 移除大小为 1 的维度 (T 维度)，然后 extractdata 提取数据
    source = extractdata(squeeze(source_features));
    target = extractdata(squeeze(target_features));
    % 现在 source 和 target 都是普通的 (feature_dim x batch_size) 矩阵

    d = size(source, 1);
    ns = size(source, 2);
    nt = size(target, 2);

    % 后续所有操作都在普通矩阵上进行，不再有 dlarray 维度标签问题
    mu_s = mean(source, 2);
    source_c = source - mu_s;
    cov_s = (source_c * source_c') / (ns - 1 + 1e-6);

    mu_t = mean(target, 2);
    target_c = target - mu_t;
    cov_t = (target_c * target_c') / (nt - 1 + 1e-6);
    
    loss = sum((cov_s - cov_t).^2, 'all') / (4 * d * d);
end
% =======================================================================