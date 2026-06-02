%% ========================================================================
%  Adaptive Contrast-Optimized Boundary Extraction (ACOBE) 
%  Hybrid Ant and Bee Colony Optimization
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
outputFolder = fullfile(desktopPath, 'ACOBE_output');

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
%  Parameter Ranges
%  ========================================================================
cannyRange = [0.001 0.10; 0.11 0.30];
sigmaRange = [0.01 3.50];
clipRange  = [0.01 1.0];
tileRange  = [4 16];

%% ========================================================================
%  Optimisation Parameters
%  ========================================================================
numAnts = 20;
numBees = 20;
maxIterations = 10;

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

    if size(img,3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end

    gray = im2uint8(gray);

    % Reference edge using Sobel
    refEdge = logical(edge(gray,'sobel'));

    objectiveFcn = @(p) fitnessFoM(gray,p,refEdge);

    ants = initSolutions(numAnts,cannyRange,sigmaRange,clipRange,tileRange);
    bees = initSolutions(numBees,cannyRange,sigmaRange,clipRange,tileRange);

    bestFitness = -inf;
    bestSol = ants(1,:);   % safe initialisation

    %% ================= Hybrid ACO-BCO Search ============================
    for iter = 1:maxIterations

        for i = 1:numAnts
            cand = perturb(ants(i,:),cannyRange,sigmaRange,clipRange,tileRange);
            fit  = objectiveFcn(cand);
            if fit > bestFitness
                bestFitness = fit;
                bestSol = cand;
            end
        end

        for j = 1:numBees
            cand = perturb(bees(j,:),cannyRange,sigmaRange,clipRange,tileRange);
            fit  = objectiveFcn(cand);
            if fit > bestFitness
                bestFitness = fit;
                bestSol = cand;
            end
        end
    end

    %% ================= Final Detection and Timing =======================
    tic;
    [~, optEdges] = optimisedCanny(gray,bestSol);
    execTime_ms = toc * 1000;

    optEdges = logical(optEdges);

    %% ================= Evaluation Metrics ===============================
    rmseVal = sqrt(mean((double(optEdges(:)) - double(refEdge(:))).^2));
    psnrVal = psnr(uint8(optEdges)*255, uint8(refEdge)*255);
    fomVal  = prattFoM(optEdges,refEdge);
    ecVal = edgeContinuity(optEdges);
    eiVal = edgeIntensity(optEdges, gray);


    %% ================= Save Image ======================================
    [~,name,~] = fileparts(imageFiles(idx).name);
    imwrite(optEdges, fullfile(outputFolder, name + "_ACOBE.png"));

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
%  Save Metrics Table
%  ========================================================================
metricsTable = cell2table(metricsAll,...
    'VariableNames',{'ImageName','PSNR_dB','RMSE','PrattFoM','EdgeContinuity','EdgeIntensity','ExecTime_ms'});

writetable(metricsTable, fullfile(outputFolder,'ACOBE_metrics.xlsx'));
disp("ACOBE processing completed. Results saved to Desktop.");

%% ========================================================================
%  Helper Functions
%  ========================================================================

function [edges, enhanced] = optimisedCanny(gray,p)
    edges = edge(gray,'canny',[p(1) p(2)],p(3));
    enhanced = adapthisteq(uint8(edges*255),...
        'ClipLimit',p(4),'NumTiles',[p(5) p(5)]);
    enhanced = imbinarize(enhanced);
end

function fit = fitnessFoM(img,p,ref)
    [~,e] = optimisedCanny(img,p);
    fit = prattFoM(e,ref);
end

function fom = prattFoM(det, ref)
    det = logical(det);
    ref = logical(ref);

    if ~any(det(:)) || ~any(ref(:))
        fom = 0;
        return;
    end

    D = bwdist(ref);
    alpha = 1/9;
    d = D(det);

    fom = sum(1 ./ (1 + alpha * d.^2)) / max(nnz(det), nnz(ref));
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

function sols = initSolutions(n,cR,sR,clR,tR)
    sols = zeros(n,5);
    for i = 1:n
        sols(i,:) = [
            randRange(cR(1,:))
            randRange(cR(2,:))
            randRange(sR)
            randRange(clR)
            round(randRange(tR))
        ];
    end
end

function ns = perturb(s,cR,sR,clR,tR)
    ns = s + 0.1*(rand(1,5)-0.5);
    ns(1) = min(max(ns(1),cR(1,1)),cR(1,2));
    ns(2) = min(max(ns(2),cR(2,1)),cR(2,2));
    ns(3) = min(max(ns(3),sR(1)),sR(2));
    ns(4) = min(max(ns(4),clR(1)),clR(2));
    ns(5) = round(min(max(ns(5),tR(1)),tR(2)));
end

function v = randRange(r)
    v = r(1) + (r(2)-r(1))*rand;
end
