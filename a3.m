    % =========================================================================
% 任务1：数据分析与故障特征提取 - MATLAB 实现 (最终版)
% 作者: GitHub Copilot
% 日期: 2025-09-22
% 功能: 
% 1. 加载源域和目标域数据。
% 2. 对数据进行预处理（重采样、去噪、分段）。
% 3. 从时域、频域、时频域（包络谱）提取全面的特征。
% 4. 为每种故障类型生成并保存中文版的多合一可视化分析图。
% 5. 将提取的特征保存为CSV文件。
% 6. 在命令窗口以文字形式总结输出处理结果。
% =========================================================================

%% 1. 配置参数
clear; clc; close all;

% 数据路径
base_path = './数据集/'; % 包含“源域数据集”和“目标域数据集”的根目录
source_domain_path = fullfile(base_path, '源域数据集');
target_domain_path = fullfile(base_path, '目标域数据集');
output_path = './output_features/'; % 特征文件和图像的输出路径
if ~exist(output_path, 'dir'), mkdir(output_path); end

% 预处理参数
target_fs = 32000;       % 目标采样率 (Hz)，统一采样率便于比较
segment_len = 2048;      % 信号段长度，2^n形式便于FFT
overlap_ratio = 0.5;     % 重叠率，增加样本数量

% 初始化特征表和可视化追踪器
feature_table = table();
visualized_labels = containers.Map('KeyType','char','ValueType','logical'); % 用于追踪哪些标签已被可视化

%% 2. 处理源域数据
disp('--- 正在处理源域数据 ---');
% 分别处理不同采样率的源域数据
feature_table = [feature_table; process_domain_data(fullfile(source_domain_path, '12kHz_DE_data'), 12000, 'Source', segment_len, overlap_ratio, target_fs, output_path, visualized_labels)];
feature_table = [feature_table; process_domain_data(fullfile(source_domain_path, '48kHz_DE_data'), 48000, 'Source', segment_len, overlap_ratio, target_fs, output_path, visualized_labels)];
feature_table = [feature_table; process_domain_data(fullfile(source_domain_path, '48kHz_Normal_data'), 48000, 'Source', segment_len, overlap_ratio, target_fs, output_path, visualized_labels)];

%% 3. 处理目标域数据
disp('--- 正在处理目标域数据 ---');
% 假设目标域采样率与target_fs一致或在process_file中处理
feature_table = [feature_table; process_domain_data(target_domain_path, target_fs, 'Target', segment_len, overlap_ratio, target_fs, output_path, visualized_labels)];

%% 4. 保存特征数据集
output_filename = fullfile(output_path, 'comprehensive_features.csv');
writetable(feature_table, output_filename);
disp(' ');
disp('--- 特征提取与数据保存完成 ---');

%% 5. 结果总结输出
disp('======================= 运行结果总结 =======================');
disp(' ');
disp('1. 数据预处理参数:');
fprintf('   - 信号段长度 (Segment Length): %d 点\n', segment_len);
fprintf('   - 重叠率 (Overlap Ratio): %.2f %%\n', overlap_ratio * 100);
fprintf('   - 统一目标采样率 (Target Sample Rate): %d Hz\n', target_fs);
disp(' ');

disp('2. 特征数据集概览:');
num_samples = height(feature_table);
num_features = width(feature_table) - 2; % 减去 'domain' 和 'label'
fprintf('   - 提取的样本总数: %d\n', num_samples);
fprintf('   - 每个样本的特征维度: %d\n', num_features);
disp(' ');

disp('3. 各类别样本数量分布:');
if ~isempty(feature_table)
    label_counts = groupcounts(feature_table, 'label');
    for i = 1:height(label_counts)
        fprintf('   - 标签 ''%s'': %d 个样本\n', label_counts.label{i}, label_counts.GroupCount(i));
    end
else
    disp('   - 未能成功提取任何样本。');
end
disp(' ');

disp('4. 输出文件路径:');
fprintf('   - 特征数据CSV文件: %s\n', output_filename);
fprintf('   - 特征可视化图像  : %s\n', output_path);
disp(' ');
disp('================================================================');


%% --------------------------- 辅助函数部分 ---------------------------

%% 主域处理函数
function domain_table = process_domain_data(folder_path, original_fs, domain_type, seg_len, overlap_ratio, target_fs, output_path, visualized_labels)
    domain_table = table();
    if ~exist(folder_path, 'dir')
        warning('目录不存在: %s', folder_path);
        return;
    end
    
    disp(['正在加载: ', folder_path]);
    mat_files = dir(fullfile(folder_path, '**', '*.mat'));
    
    for i = 1:length(mat_files)
        file_info = mat_files(i);
        file_path = fullfile(file_info.folder, file_info.name);
        
        if strcmp(domain_type, 'Source')
            label = extract_label_from_filename(file_info.name);
            if strcmp(label, 'Unknown'), continue; end
        else
            label = 'Unknown_Target'; % 目标域标签未知
        end
        
        temp_table = process_file(file_path, original_fs, target_fs, seg_len, overlap_ratio, domain_type, label, output_path, visualized_labels);
        domain_table = [domain_table; temp_table];
    end
end

%% 文件处理与特征提取核心函数
function T = process_file(file_path, original_fs, target_fs, seg_len, overlap_ratio, domain, label, output_path, visualized_labels)
    try
        data_struct = load(file_path);
        signal_data = extract_signal_from_struct(data_struct);
        if isempty(signal_data), T = table(); return; end

        if original_fs ~= target_fs
            signal_data = resample(signal_data, target_fs, original_fs);
        end
        nyquist = target_fs / 2;
        [b, a] = butter(4, 0.8 * nyquist / nyquist, 'low');
        signal_data = filtfilt(b, a, signal_data);

        step = round(seg_len * (1 - overlap_ratio));
        segments = buffer(signal_data, seg_len, seg_len - step, 'nodelay')';
        if size(segments, 2) < seg_len, T = table(); return; end

        num_segments = size(segments, 1);
        features_list = cell(num_segments, 1);
        for i = 1:num_segments
            segment = segments(i, :);
            segment = (segment - mean(segment)) / std(segment);
            features_list{i} = extract_all_features(segment, target_fs);
            
            if ~isKey(visualized_labels, label)
                disp([' -> 正在为标签 [', label, '] 生成可视化图像...']);
                visualize_features_cn(segment, target_fs, label, output_path);
                visualized_labels(label) = true;
            end
        end

        T = struct2table([features_list{:}], 'AsArray', true);
        T.domain = repmat({domain}, num_segments, 1);
        T.label = repmat({label}, num_segments, 1);
    catch ME
        warning('处理文件 %s 时发生错误: %s', file_path, ME.message);
        T = table();
    end
end

%% 从文件名精确提取故障标签
function label = extract_label_from_filename(filename)
    if contains(filename, 'Normal', 'IgnoreCase', true)
        label = 'Normal';
    elseif contains(filename, 'B', 'IgnoreCase',true)
        label = 'Ball_Fault';
    elseif contains(filename, 'IR', 'IgnoreCase',true)
        label = 'Inner_Race_Fault';
    elseif contains(filename, 'OR', 'IgnoreCase',true)
        label = 'Outer_Race_Fault';
    else
        label = 'Unknown';
    end
end

%% 智能提取信号
function signal_data = extract_signal_from_struct(data_struct)
    fields = fieldnames(data_struct);
    signal_data = [];
    key_priority = {'DE_time', 'FE_time', 'BA_time'};
    
    for p = 1:length(key_priority)
        for i = 1:length(fields)
            if endsWith(fields{i}, key_priority{p})
                signal_data = data_struct.(fields{i});
                signal_data = signal_data(:); return;
            end
        end
    end
    
    max_len = 0;
    for i = 1:length(fields)
        val = data_struct.(fields{i});
        if isnumeric(val) && isvector(val) && length(val) > max_len
            signal_data = val;
            max_len = length(val);
        end
    end
    if ~isempty(signal_data), signal_data = signal_data(:); end
end

%% 特征提取总函数
function features = extract_all_features(segment, fs)
    features = struct();
    f_time = extract_time_features(segment);
    f_freq = extract_freq_features(segment, fs);
    f_env = extract_envelope_features(segment, fs);
    
    fields = fieldnames(f_time);
    for i = 1:length(fields), features.(fields{i}) = f_time.(fields{i}); end
    fields = fieldnames(f_freq);
    for i = 1:length(fields), features.(fields{i}) = f_freq.(fields{i}); end
    fields = fieldnames(f_env);
    for i = 1:length(fields), features.(fields{i}) = f_env.(fields{i}); end
end

%% 时域特征提取
function f = extract_time_features(x)
    f.mean = mean(x); f.std = std(x); f.rms = rms(x);
    f.max = max(x); f.min = min(x);
    f.peak2peak = f.max - f.min;
    f.skewness = skewness(x); f.kurtosis = kurtosis(x);
    f.energy = sum(x.^2);
    
    abs_mean = mean(abs(x));
    if f.rms > 1e-6 && abs_mean > 1e-6
        f.crest_factor = f.max / f.rms;
        f.impulse_factor = f.max / abs_mean;
        f.shape_factor = f.rms / abs_mean;
    else
        f.crest_factor=0; f.impulse_factor=0; f.shape_factor=0;
    end
end

%% 频域特征提取 (增强)
function f = extract_freq_features(x, fs)
    N = length(x); Y = fft(x); P2 = abs(Y/N);
    P1 = P2(1:floor(N/2)+1); P1(2:end-1) = 2*P1(2:end-1);
    freq = (0:(N/2)) * fs / N;
    
    sum_P1 = sum(P1);
    if sum_P1 > 1e-6
        norm_P1 = P1 / sum_P1;
        f.spectral_centroid = sum(freq' .* norm_P1);
        f.spectral_spread = sqrt(sum(((freq' - f.spectral_centroid).^2) .* norm_P1));
        f.spectral_skewness = skewness(norm_P1);
        f.spectral_kurtosis = kurtosis(norm_P1);
    else
        f.spectral_centroid=0; f.spectral_spread=0; f.spectral_skewness=0; f.spectral_kurtosis=0;
    end
end

%% 包络分析特征提取 (增强)
function f = extract_envelope_features(x, fs)
    try
        env_signal = abs(hilbert(x));
        f.env_mean = mean(env_signal); f.env_std = std(env_signal);
        f.env_skewness = skewness(env_signal); f.env_kurtosis = kurtosis(env_signal);
        
        N = length(env_signal);
        Y_env = fft(env_signal - mean(env_signal));
        P2_env = abs(Y_env / N); P1_env = P2_env(1:floor(N/2)+1);
        P1_env(2:end-1) = 2 * P1_env(2:end-1);
        
        [max_amp, idx] = max(P1_env);
        f.env_peak_amp = max_amp;
        f.env_peak_freq = (idx-1) * fs / N;
    catch
        f.env_mean=0; f.env_std=0; f.env_skewness=0; f.env_kurtosis=0;
        f.env_peak_amp=0; f.env_peak_freq=0;
    end
end

%% 特征可视化函数 (中文版)
function visualize_features_cn(segment, fs, label, output_path)
    fig = figure('Visible', 'off', 'Position', [100, 100, 1200, 800]);
    
    % 1. 时域波形
    subplot(2, 2, 1);
    time_axis = (0:length(segment)-1) / fs;
    plot(time_axis, segment);
    title('时域波形图');
    xlabel('时间 (s)'); ylabel('幅值');
    grid on;

    % 2. 频域谱图 (FFT)
    subplot(2, 2, 2);
    N = length(segment);
    Y = fft(segment); P2 = abs(Y/N); P1 = P2(1:floor(N/2)+1);
    P1(2:end-1) = 2*P1(2:end-1);
    freq_axis = (0:(N/2)) * fs / N;
    plot(freq_axis, P1);
    title('频域频谱图 (FFT)');
    xlabel('频率 (Hz)'); ylabel('幅值');
    xlim([0, fs/2]); grid on;

    % 3. 包络信号
    subplot(2, 2, 3);
    env_signal = abs(hilbert(segment));
    plot(time_axis, segment, 'c'); hold on;
    plot(time_axis, env_signal, 'r', 'LineWidth', 1.5);
    title('原始信号及其包络线');
    xlabel('时间 (s)'); ylabel('幅值');
    legend('原始信号', '包络线'); grid on; hold off;

    % 4. 包络谱
    subplot(2, 2, 4);
    env_dc_removed = env_signal - mean(env_signal);
    Y_env = fft(env_dc_removed); P2_env = abs(Y_env/N);
    P1_env = P2_env(1:floor(N/2)+1); P1_env(2:end-1) = 2*P1_env(2:end-1);
    plot(freq_axis, P1_env);
    title('包络谱');
    xlabel('频率 (Hz)'); ylabel('幅值');
    xlim([0, fs/8]); grid on;

    % 添加总标题并保存
    sgtitle(['特征可视化 - 故障类型: ', strrep(label, '_', ' ')], 'FontSize', 14, 'FontWeight', 'bold');
    saveas(fig, fullfile(output_path, ['visualization_cn_', label, '.png']));
    close(fig);
end