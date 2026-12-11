%% MFC-3 CORROSION PROJECT - RANDOMIZED RUN VERSION
% Each execution creates a fresh synthetic dataset and recalculates all
% analyses, fitted parameters, simulations, and figures.
% Synthetic results are for academic demonstration only.

clear; clc; close all;
rng('shuffle');                         % Start with a fresh random stream on every run
runSeed = randi(2^31-1);                 % Record a unique run seed for reproducibility
rng(runSeed,'twister');

out = fullfile(pwd, ['results_run_' datestr(now,'yyyymmdd_HHMMSS_FFF') '_' num2str(runSeed)]);
if ~exist(out,'dir'), mkdir(out); end

%% 1. Generate a new synthetic dataset (500 observations)
N = 500;
C = 0.10 + 0.90*rand(N,1);              % Dimensionless concentration
T_C = 20 + 60*rand(N,1);                % Temperature in Celsius
pH = 3.5 + 4.5*rand(N,1);              % pH
v = 0.2 + 2.8*rand(N,1);                % Velocity (m/s)
T_K = T_C + 273.15;

% Slight run-to-run variation in the synthetic system makes changes easier
% to see in the plots. These are illustrative simulation parameters.
k0_true = 2.10e5 * exp(0.08*randn);
Ea_true = 35159 + 1200*randn;           % J/mol
n_true = 1.02284 + 0.04*randn;
Rgas = 8.314;
rate_clean = k0_true .* C.^n_true .* exp(-Ea_true./(Rgas*T_K)) .* ...
             exp(0.12*(7-pH)) .* (1+0.08*v);
noise = exp(0.035*randn(N,1));           % Multiplicative synthetic noise
y = rate_clean .* noise;

sample_id = (1:N)';
dataTable = table(sample_id,C,T_C,pH,v,y, ...
    'VariableNames',{'sample_id','concentration','temperature_C','pH','velocity_m_s','corrosion_rate'});
writetable(dataTable,fullfile(out,'synthetic_corrosion_dataset.csv'));

%% 2. Descriptive statistics, covariance and correlation
X = [C T_C pH v];
names = {'Concentration','Temperature_C','pH','Velocity','Corrosion_Rate'};
allData = [X y];
summaryTable = table(names',mean(allData)',std(allData)',min(allData)',max(allData)', ...
    'VariableNames',{'Variable','Mean','StdDev','Minimum','Maximum'});
writetable(summaryTable,fullfile(out,'descriptive_statistics.csv'));
covMat = cov(allData);
corrMat = corrcoef(allData);
% Save labelled matrices so each row/column can be identified in Excel.
matNames = {'Concentration','Temperature_C','pH','Velocity','Corrosion_Rate'};
covExport = [table(names','VariableNames',{'Variable'}), ...
             array2table(covMat,'VariableNames',matNames)];
corrExport = [table(names','VariableNames',{'Variable'}), ...
              array2table(corrMat,'VariableNames',matNames)];
writetable(covExport,fullfile(out,'covariance_matrix.csv'));
writetable(corrExport,fullfile(out,'correlation_matrix.csv'));

%% 3. Fit Arrhenius-type model using ordinary gradient descent
% log(y) - known pH and velocity terms = log(k0)+n*log(C)-Ea/(R*T)
target = log(y) - 0.12*(7-pH) - log(1+0.08*v);
A = [ones(N,1), log(C), -1./(Rgas*T_K)];
muA = mean(A,1); sdA = std(A,0,1); sdA(1)=1;
Az = (A-muA)./sdA;
bMean = mean(target);                 % Center target so intercept is fitted correctly
b = target-bMean;
theta = zeros(3,1);
alpha = 0.05;
maxIter = 12000;
lossHistory = zeros(maxIter,1);
for iter = 1:maxIter
    err = Az*theta-b;
    grad = (2/N)*(Az'*err);
    theta = theta-alpha*grad;
    lossHistory(iter) = mean((Az*theta-b).^2);
    if iter>20 && abs(lossHistory(iter)-lossHistory(iter-1))<1e-13
        lossHistory = lossHistory(1:iter);
        break;
    end
end
coef = theta./sdA';
% A columns are [1, log(C), -1/(R*T)]; restore the target mean.
logk0 = bMean - muA(2)*coef(2) - muA(3)*coef(3);
n_est = coef(2); Ea_est = coef(3);
k0_est = exp(logk0);
prediction = k0_est.*C.^n_est.*exp(-Ea_est./(Rgas*T_K)).* ...
            exp(0.12*(7-pH)).*(1+0.08*v);
R2 = 1-sum((y-prediction).^2)/sum((y-mean(y)).^2);
RMSE = sqrt(mean((y-prediction).^2));
MAE = mean(abs(y-prediction));
metrics = table(k0_est,Ea_est/1000,n_est,R2,RMSE,MAE,numel(lossHistory), ...
 'VariableNames',{'k0','Ea_kJ_mol','n','R_squared_in_sample','RMSE_in_sample','MAE_in_sample','Iterations'});
writetable(metrics,fullfile(out,'model_metrics.csv'));
writetable(table((1:numel(lossHistory))',lossHistory, ...
 'VariableNames',{'Iteration','MeanSquaredLogError'}),fullfile(out,'gradient_descent_history.csv'));
writetable(table(sample_id,y,prediction, ...
 'VariableNames',{'sample_id','synthetic_response','predicted_rate'}), ...
 fullfile(out,'observed_vs_predicted.csv'));

%% 4. SVD of standardized four-input matrix
Xmean = mean(X,1); Xstd = std(X,0,1);
Z = (X-Xmean)./Xstd;
[U,S,V] = svd(Z,'econ');
svals = diag(S); energyPct = 100*svals.^2/sum(svals.^2);
svdTable = table((1:numel(svals))',svals,energyPct,cumsum(energyPct), ...
 'VariableNames',{'Component','Singular_Value','Energy_Percent','Cumulative_Energy_Percent'});
writetable(svdTable,fullfile(out,'svd_results.csv'));
scores = U*S;
writetable(table(scores(:,1),scores(:,2),'VariableNames',{'SVD_Score1','SVD_Score2'}), ...
 fullfile(out,'svd_scores.csv'));
Zrank2 = U(:,1:2)*S(1:2,1:2)*V(:,1:2)';
rank2RMSE = sqrt(mean((Z(:)-Zrank2(:)).^2));
writetable(table(2,rank2RMSE,'VariableNames',{'Rank','Standardized_Reconstruction_RMSE'}), ...
 fullfile(out,'svd_rank2_summary.csv'));

%% 5. Multivariate Gaussian sample generation
SigmaX = cov(X);
% Small diagonal regularization protects Cholesky against numerical issues.
L = chol(SigmaX + 1e-10*eye(4),'lower');
gaussianInputs = randn(N,4)*L' + Xmean;
gaussianTable = array2table(gaussianInputs,'VariableNames', ...
 {'Concentration','Temperature_C','pH','Velocity'});
writetable(gaussianTable,fullfile(out,'multivariate_gaussian_samples.csv'));

%% 6. Markov chain with illustrative transition assumptions
P = [0.85 0.13 0.02; 0.10 0.75 0.15; 0.03 0.17 0.80];
% Simulate one stochastic path so the Markov graph changes on each run.
statePath = zeros(11,1);
statePath(1) = 1;                       % Start in Low state
for q=2:11
    probs = P(statePath(q-1),:);
    statePath(q) = find(rand <= cumsum(probs),1,'first');
end
stateProb = zeros(11,3);
for q=1:11, stateProb(q,statePath(q))=1; end
writematrix(P,fullfile(out,'markov_transition_matrix.csv'));
writetable(table((0:10)',statePath,stateProb(:,1),stateProb(:,2),stateProb(:,3), ...
 'VariableNames',{'Step','State_Code','Low','Medium','High'}), ...
 fullfile(out,'markov_state_probabilities.csv'));

%% 7. Transport-reaction PDE by explicit finite differences
x = linspace(0,10,80)'; dx=x(2)-x(1);
dt=0.025;
u=mean(v);                              % Run-specific mean flow velocity
D=0.004*(0.9+0.2*rand);                % Illustrative run-specific diffusion
kr=0.006*(0.9+0.2*rand);               % Illustrative run-specific reaction
inletC=mean(C);                         % Run-specific inlet concentration
totalTime=100;
steps=round(totalTime/dt);
conc=zeros(size(x)); conc(1)=inletC;
for q=1:steps
    old=conc; next=old;
    next(2:end-1)=old(2:end-1) ...
      -u*dt/dx*(old(2:end-1)-old(1:end-2)) ...
      +D*dt/dx^2*(old(3:end)-2*old(2:end-1)+old(1:end-2)) ...
      -kr*dt*old(2:end-1);
    next(1)=inletC; next(end)=next(end-1);
    conc=max(next,0);
end
pdeTable=table(x,conc,'VariableNames',{'Position_m','Concentration'});
writetable(pdeTable,fullfile(out,'pde_concentration_profile.csv'));

%% 8. Local corrosion-rate profile and illustrative thickness
Tref=mean(T_C)+273.15; pHref=mean(pH); vRef=mean(v);
localRate=k0_est.*max(conc,eps).^n_est.*exp(-Ea_est./(Rgas*Tref)) ...
          .*exp(0.12*(7-pHref)).*(1+0.08*vRef);
writetable(table(x,conc,localRate,'VariableNames', ...
 {'Position_m','Concentration','Local_Corrosion_Rate'}), ...
 fullfile(out,'local_corrosion_rate_profile.csv'));
initialThickness=10; assumedScale=0.01; years=0:1:20;
referenceRate=median(prediction);
remaining=max(initialThickness-referenceRate*assumedScale*years,0);
writetable(table(years',remaining','VariableNames',{'Illustrative_Year','Remaining_Wall_Thickness_mm'}), ...
 fullfile(out,'illustrative_wall_thickness.csv'));

%% 9. Randomly select points for graph labels
labelIdx=randperm(N,min(8,N));
writetable(dataTable(labelIdx,:),fullfile(out,'randomly_selected_graph_points.csv'));

%% 10. Generate graphs (all regenerated on every run)
% Frequency polygon: line-based distribution plot (no bars).
[counts,edges]=histcounts(y,25);
centres=(edges(1:end-1)+edges(2:end))/2;
fig=figure('Visible','on'); plot(centres,counts,'-o','LineWidth',1.4,'MarkerSize',4); grid on;
xlabel('Corrosion rate (arbitrary units)'); ylabel('Frequency'); title('Synthetic Corrosion Rate Distribution (Frequency Polygon)');
saveas(fig,fullfile(out,'01_rate_distribution.png')); drawnow;

fig=figure('Visible','on'); scatter(T_C,y,18,'filled'); hold on;
xlabel('Temperature (°C)'); ylabel('Corrosion rate'); title('Temperature vs Synthetic Corrosion Rate'); grid on;
for q=1:numel(labelIdx), i=labelIdx(q); text(T_C(i),y(i),sprintf(' %d',i),'FontSize',7); end
saveas(fig,fullfile(out,'02_temperature_vs_rate.png')); drawnow;

% Correlation plot: blue-white-red diverging palette and full numeric annotations.
% Correlation is dimensionless and ranges from -1 to +1.
plotNames = {'Concentration','Temperature (°C)','pH','Velocity (m/s)','Corrosion rate'};
fig=figure('Visible','on','Color','w','Position',[80 60 1450 1080]);
ax=axes('Parent',fig,'Position',[0.20 0.23 0.60 0.64]);
imagesc(ax,corrMat,[-1 1]); axis(ax,'square');

% Custom correlation palette: navy (negative) -> white (zero) -> red (positive).
nHalf=128;
blue=[0.08 0.22 0.62]; white=[1 1 1]; red=[0.75 0.10 0.16];
tHalf=linspace(0,1,nHalf)';
corrMap=[blue+(white-blue).*tHalf; white+(red-white).*tHalf];
colormap(ax,corrMap);
cb=colorbar(ax); cb.Label.String='Pearson correlation';
cb.Ticks=-1:0.25:1;

set(ax,'XTick',1:5,'XTickLabel',plotNames,'YTick',1:5,'YTickLabel',plotNames, ...
    'XTickLabelRotation',30,'FontSize',12,'TickLength',[0 0], ...
    'TickLabelInterpreter','none','Layer','top');
for rr=1:5
    for cc=1:5
        text(ax,cc,rr,sprintf('%.3f',corrMat(rr,cc)), ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontWeight','bold','FontSize',12,'Color','k', ...
            'BackgroundColor','w','Margin',3,'EdgeColor',[0.25 0.25 0.25]);
    end
end
xlabel(ax,'Input and output variables','FontWeight','bold');
ylabel(ax,'Input and output variables','FontWeight','bold');
title(ax,'Pearson Correlation Matrix — All Five Variables','FontSize',16);
saveas(fig,fullfile(out,'03_correlation_matrix.png')); drawnow;

fig=figure('Visible','on'); scatter(y,prediction,18,'filled'); hold on;
lims=[min([y;prediction]) max([y;prediction])]; plot(lims,lims,'k--','LineWidth',1.2);
xlabel('Synthetic response'); ylabel('Predicted rate'); title(sprintf('Observed vs Predicted (R^2=%.4f)',R2)); grid on;
saveas(fig,fullfile(out,'04_observed_vs_predicted.png')); drawnow;

fig=figure('Visible','on'); plot(1:numel(lossHistory),lossHistory,'LineWidth',1.4);
xlabel('Iteration'); ylabel('Mean squared log error'); title('Gradient Descent Convergence'); grid on;
saveas(fig,fullfile(out,'05_gradient_descent_convergence.png')); drawnow;

fig=figure('Visible','on'); plot(1:numel(svals),energyPct,'-o','LineWidth',1.5,'MarkerSize',6);
xlabel('SVD component'); ylabel('Energy (%)'); title('SVD Singular-Value Energy'); grid on;
saveas(fig,fullfile(out,'06_svd_energy.png')); drawnow;

fig=figure('Visible','on'); scatter(scores(:,1),scores(:,2),18,'filled');
xlabel('SVD score 1'); ylabel('SVD score 2'); title('SVD Score Plot'); grid on;
saveas(fig,fullfile(out,'07_svd_scores.png')); drawnow;

fig=figure('Visible','on'); plot(0:10,stateProb,'LineWidth',1.5);
xlabel('Transition step'); ylabel('State probability'); legend('Low','Medium','High','Location','best');
title('Markov State Probabilities (Illustrative)'); grid on;
saveas(fig,fullfile(out,'08_markov_probabilities.png')); drawnow;

fig=figure('Visible','on'); plot(x,conc,'LineWidth',1.5);
xlabel('Pipeline position (m)'); ylabel('Concentration'); title('Transport-Reaction PDE Profile'); grid on;
saveas(fig,fullfile(out,'09_pde_concentration.png')); drawnow;

fig=figure('Visible','on'); plot(x,localRate,'LineWidth',1.5);
xlabel('Pipeline position (m)'); ylabel('Local corrosion rate'); title('Local Corrosion-Rate Profile'); grid on;
saveas(fig,fullfile(out,'10_local_rate_profile.png')); drawnow;

fig=figure('Visible','on'); plot(years,remaining,'LineWidth',1.5);
xlabel('Illustrative time (years)'); ylabel('Remaining wall thickness (mm)');
title('Illustrative Remaining Wall Thickness'); grid on;
saveas(fig,fullfile(out,'11_wall_thickness.png')); drawnow;

% Covariance plot: distinct purple-yellow-green diverging palette.
% Raw covariance values are retained; units and scales affect their magnitude.
fig=figure('Visible','on','Color','w','Position',[80 60 1450 1080]);
ax=axes('Parent',fig,'Position',[0.20 0.23 0.60 0.64]);
covLimit=max(abs(covMat(:)));
if covLimit==0, covLimit=1; end
imagesc(ax,covMat,[-covLimit covLimit]); axis(ax,'square');

% Custom covariance palette: purple (negative) -> pale yellow (near zero) -> green (positive).
nHalf=128;
purple=[0.35 0.12 0.55]; paleYellow=[1.00 0.96 0.72]; green=[0.10 0.52 0.30];
tHalf=linspace(0,1,nHalf)';
covMap=[purple+(paleYellow-purple).*tHalf; paleYellow+(green-paleYellow).*tHalf];
colormap(ax,covMap);
cb=colorbar(ax); cb.Label.String='Covariance (original units)';
cb.Ticks=linspace(-covLimit,covLimit,5);

set(ax,'XTick',1:5,'XTickLabel',plotNames,'YTick',1:5,'YTickLabel',plotNames, ...
    'XTickLabelRotation',30,'FontSize',12,'TickLength',[0 0], ...
    'TickLabelInterpreter','none','Layer','top');
for rr=1:5
    for cc=1:5
        text(ax,cc,rr,sprintf('%.4g',covMat(rr,cc)), ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontWeight','bold','FontSize',11,'Color','k', ...
            'BackgroundColor','w','Margin',3,'EdgeColor',[0.25 0.25 0.25]);
    end
end
xlabel(ax,'Input and output variables','FontWeight','bold');
ylabel(ax,'Input and output variables','FontWeight','bold');
title(ax,{'Covariance Matrix — All Five Variables', ...
    'Raw values; variable units and scales affect magnitude'},'FontSize',16);
saveas(fig,fullfile(out,'12_covariance_matrix.png')); drawnow;

fig=figure('Visible','on'); scatter3(C,T_C,y,18,v,'filled'); colorbar;
xlabel('Concentration'); ylabel('Temperature (°C)'); zlabel('Corrosion rate');
title('Randomized Input Conditions and Corrosion Response'); grid on;
saveas(fig,fullfile(out,'13_randomized_3d_data.png')); drawnow;

%% 11. Run summary
fid=fopen(fullfile(out,'RUN_SUMMARY.txt'),'w');
fprintf(fid,'MFC-3 randomized synthetic corrosion modelling run\n');
fprintf(fid,'Generated: %s\n',datestr(now));
fprintf(fid,'Rows: %d\nRandom seed: %d\n',N,runSeed);
fprintf(fid,'Synthetic generator k0: %.8g\nGenerator Ea (kJ/mol): %.8f\nGenerator n: %.8f\n',k0_true,Ea_true/1000,n_true);
fprintf(fid,'Fitted k0: %.8g\nFitted Ea (kJ/mol): %.8f\nFitted n: %.8f\n',k0_est,Ea_est/1000,n_est);
fprintf(fid,'In-sample R2: %.8f\nRMSE: %.8f\nMAE: %.8f\n',R2,RMSE,MAE);
fprintf(fid,'SVD first two components energy: %.4f%%\n',sum(energyPct(1:2)));
fprintf(fid,'All data are synthetic and illustrative, not measured pipeline data.\n');
fclose(fid);

fprintf('\nRun completed. New results saved in:\n%s\n',out);
fprintf('Random seed for this run: %d\n',runSeed);
fprintf('Mean corrosion rate this run: %.8g\n',mean(y));
fprintf('New data, fit, SVD, PDE, Markov outputs and graphs were regenerated.\n');
fprintf('Open the folder path above to find the CSV files and PNG graphs.\n');
fprintf('Reminder: results are synthetic academic demonstrations, not industrial predictions.\n');
