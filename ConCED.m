%% ========================================================================
%  Classical Canny Edge Detection (CED)
%  Benchmark Implementation for Fair Comparison with OCED
%  Author: Ameh EE
%  ========================================================================
clear; clc; close all;
rng(0);
maxNumCompThreads(1);

%% ========================================================================
%  Input and Output Paths
%  ========================================================================
inputFolder = "C:\Users\User\Desktop\Ultrasound folder\preprocessed_us";

desktopPath = fullfile(getenv('USERPROFILE'), 'Desktop');
outputFolder = fullfile(desktopPath, 'CED_output');

if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% ========================================================================
%  Load Image Files
%  ========================================================================
imageFiles = [
    dir(fullfile(inputFolder,'*.jpg'))
    dir(fullfile(inputFolder,'*.png'))
    dir(fullfile(inputFolder,'*.jpeg'))
];

numImages = min(length(imageFiles),13);

%% ========================================================================
%  Fixed Classical Canny Parameters
%  ========================================================================
lowThreshold  = 0.10;
highThreshold = 0.20;
sigma         = 1.5;

%% ========================================================================
%  Metrics Storage
%  ========================================================================
metricsAll = cell(numImages,7);

%% ========================================================================
%  Main Processing Loop
%  ========================================================================
for idx = 1:numImages

    imgPath = fullfile(inputFolder,imageFiles(idx).name);
    img = imread(imgPath);

    if size(img,3)==3
        gray = rgb2gray(img);
    else
        gray = img;
    end

    % Reference edge using Sobel
    refEdge = edge(gray,'sobel');

    %% ================= Classical Canny and Timing ======================
    tic;
    cannyEdges = edge(gray,'canny',[lowThreshold highThreshold],sigma);
    execTime_ms = toc * 1000;

    %% ================= Evaluation Metrics ===============================
    rmseVal = sqrt(mean((double(cannyEdges(:)) - double(refEdge(:))).^2));
    psnrVal = psnr(uint8(cannyEdges)*255, uint8(refEdge)*255);
    fomVal  = prattFoM(cannyEdges,refEdge);
    ecVal = edgeContinuity(cannyEdges);
    eiVal = edgeIntensity(cannyEdges, gray);

    %% ================= Save Edge Image =================================
    [~,name,~] = fileparts(imageFiles(idx).name);
    imwrite(cannyEdges, fullfile(outputFolder, name + "_CED.png"));

    %% ================= Store Metrics ===================================
    metricsAll(idx,:) = {
    imageFiles(idx).name,...
    round(psnrVal,4),...
    round(rmseVal,4),...
    round(fomVal,4),...
    round(ecVal,4),...
    round(eiVal,4),...
    round(execTime_ms,2)
};

end

%% ========================================================================
%  Save Metrics Table (Desktop)
%  ========================================================================
metricsTable = cell2table(metricsAll,...
    'VariableNames', {'ImageName','PSNR_dB','RMSE','PrattFoM','EdgeContinuity','EdgeIntensity','ExecTime_ms'});

writetable(metricsTable, fullfile(outputFolder,'CED_metrics.xlsx'));
disp("Classical Canny processing completed. Results saved to Desktop.");

%% ========================================================================
%  Helper Functions
%  ========================================================================

function fom = prattFoM(det,ref)
    detPts = find(det);
    refPts = find(ref);
    alpha = 1/9;
    sumVal = 0;

    for i = 1:length(detPts)
        [r1,c1] = ind2sub(size(det),detPts(i));
        dmin = inf;
        for j = 1:length(refPts)
            [r2,c2] = ind2sub(size(ref),refPts(j));
            d = hypot(r1-r2,c1-c2);
            dmin = min(dmin,d);
        end
        sumVal = sumVal + 1/(1 + alpha*dmin^2);
    end

    fom = sumVal / max(numel(detPts),numel(refPts));
end

function ec = edgeContinuity(edgeImg)
    CC = bwconncomp(edgeImg);
    if CC.NumObjects == 0
        ec = 0;
        return;
    end
    segLengths = cellfun(@numel, CC.PixelIdxList);
    ec = mean(segLengths);
end

function ei = edgeIntensity(edgeImg, gray)
    if ~any(edgeImg(:))
        ei = 0;
        return;
    end
    ei = mean(double(gray(edgeImg)));
end

