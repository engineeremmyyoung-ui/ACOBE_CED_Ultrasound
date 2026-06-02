%% ==============================================================
%  Paired Statistical Analysis: CED vs ACOBE
%  Includes:
%  - Mean ± SD
%  - Paired t-test
%  - 95% Confidence Interval
%  - Cohen's d
%  - Shapiro-Wilk normality test
%  - Saves to new Excel sheet
%  ==============================================================

clear; clc; close all;

%% ================= File Path ==================================

filePath = "C:\Users\User\Documents\StatCom.xlsx";

%% ================= Read Sheets ================================

CED  = readtable(filePath, 'Sheet', 1);
ACOBE = readtable(filePath, 'Sheet', 2);

CED  = sortrows(CED,  'ImageName');
ACOBE = sortrows(ACOBE, 'ImageName');

%% ================= Metrics ====================================

metrics = {'PSNR_dB','RMSE','PrattFoM','EdgeContinuity','EdgeIntensity','ExecTime_ms'};
alpha = 0.05;

resultsCell = {};

fprintf('\n=====================================================\n');
fprintf(' PAIRED STATISTICAL ANALYSIS: CED vs ACOBE\n');
fprintf(' Confidence Level: 95%%\n');
fprintf('=====================================================\n\n');

%% ================= Loop =======================================

for m = 1:length(metrics)

    metricName = metrics{m};

    x = CED.(metricName);
    y = OCED.(metricName);

    diffVals = y - x;

    %% -------- Mean ± SD ---------------------------------------
    meanCED  = mean(x);
    sdCED    = std(x);

    meanACOBE = mean(y);
    sdACOBE   = std(y);

    %% -------- Paired t-test + CI ------------------------------
    [~, p_t, ci, stats] = ttest(y, x, 'Alpha', alpha);

    %% -------- Wilcoxon Signed-Rank Test -------------------------
[p_wilcoxon,~,stats_w] = signrank(y, x);

if p_wilcoxon < alpha
    wilcoxResult = "Significant";
else
    wilcoxResult = "Not Significant";
end

    %% -------- Effect Size -------------------------------------
    cohen_d = mean(diffVals) / std(diffVals);

    %% -------- Normality Test (Shapiro-Wilk approximation) -----
    % Using lillietest as MATLAB built-in alternative
    [h_norm, p_norm] = lillietest(diffVals);

    if h_norm == 0
        normalityStr = "Normal";
    else
        normalityStr = "Non-Normal";
    end

    %% -------- Display -----------------------------------------
    fprintf('Metric: %s\n', metricName);
    fprintf('CED   Mean±SD: %.4f ± %.4f\n', meanCED, sdCED);
    fprintf('ACOBE  Mean±SD: %.4f ± %.4f\n', meanACOBE, sdACOBE);
    fprintf('Mean Difference: %.4f\n', mean(diffVals));
    fprintf('95%% CI: [%.4f , %.4f]\n', ci(1), ci(2));
    fprintf('Paired t-test p-value: %.6f\n', p_t);
    fprintf('Wilcoxon p-value: %.6f (%s)\n', p_wilcoxon, wilcoxResult);
    fprintf('Cohen d: %.4f\n', cohen_d);
    fprintf('Normality Test p-value: %.6f (%s)\n', p_norm, normalityStr);
    fprintf('-----------------------------------------------------\n\n');

    %% -------- Store -------------------------------------------
    resultsCell = [resultsCell;
        {metricName, ...
         sprintf('%.4f ± %.4f', meanCED, sdCED), ...
         sprintf('%.4f ± %.4f', meanACOBE, sdACOBE), ...
         mean(diffVals), ...
         sprintf('[%.4f , %.4f]', ci(1), ci(2)), ...
         p_t, p_wilcoxon, cohen_d, normalityStr}];
end

%% ================= Create Summary Table =======================

SummaryTable = cell2table(resultsCell, ...
    'VariableNames', {'Metric','CED_Mean_SD','ACOBE_Mean_SD',...
                      'Mean_Difference','CI_95percent',...
                      'p_ttest','p_wilcoxon','Cohen_d','Normality'});

%% ================= Save New Sheet =============================

writetable(SummaryTable, filePath, 'Sheet', 'Paired_Stat_Summary');

fprintf('Summary saved to sheet: Paired_Stat_Summary\n');
