% MONTE-CARLO SIMULATION Gaussian Only Assumptions
%   0) TRUE           (Known covariance Σ_TRUE)
%   1) SCM            (Sample Covariance Matrix)
%   2) OLS            (Cholesky-based Σ^{-1})
%   3) Ridge          (Cholesky-based Σ^{-1})
%   4) Lasso          (Cholesky-based Σ^{-1})
%   5) LW             (Ledoit–Wolf / OAS shrinkage on SCM, covariance Σ)
%   6) BLasso-shD     (Banded Lasso Cholesky-based Σ^{-1} with shrinkage on D)
%   7) BLasso-shD-OAS (Banded Lasso Cholesky-based Σ^{-1} with OAS shrinkage on D)
%   8) EN-HCE         (Elastic-Net-style Hybrid Covariance Estimator on SCM, OAS-based)

clear all
close all;
clc;
warning off

sizeMC = 10000;
m      = 100;
N_ref  = 60;
nu     = [];

I = eye(N_ref,N_ref);

% ================== Kelly statistics (H0) ===============================
Kelly_TRUE           = zeros(sizeMC,1);
Kelly_SCM            = zeros(sizeMC,1);
Kelly_CHOLESKYOLS    = zeros(sizeMC,1);
Kelly_RIDGE          = zeros(sizeMC,1);
Kelly_LASSO          = zeros(sizeMC,1);
Kelly_LW             = zeros(sizeMC,1);
Kelly_BLASSOshD      = zeros(sizeMC,1);   % 6) BLasso-shD
Kelly_BLASSOshDOAS   = zeros(sizeMC,1);   % 7) BLasso-shD-OAS
Kelly_ENHCE          = zeros(sizeMC,1);   % 8) EN-HCE (precision of hybrid Σ_EN)

% ================== Kelly statistics (H1) ===============================
cellule_TRUE         = zeros(sizeMC, 1);
cellule_SCM          = zeros(sizeMC, 1);
cellule_CHOLESKYOLS  = zeros(sizeMC, 1);
cellule_RIDGE        = zeros(sizeMC, 1);
cellule_LASSO        = zeros(sizeMC, 1);
cellule_LW           = zeros(sizeMC, 1);
cellule_BLASSOshD    = zeros(sizeMC, 1);  % 6)
cellule_BLASSOshDOAS = zeros(sizeMC, 1);  % 7)
cellule_ENHCE        = zeros(sizeMC, 1);  % 8)

% ================== Covariance / precision storages (1 realization) =====
Mest_SCM             = zeros(m,m);
Mest_CHOLESKYOLS     = zeros(m,m);
Mest_RIDGE_INV       = zeros(m,m);
Mest_LASSO_INV       = zeros(m,m);
Mest_LW              = zeros(m,m);
Mest_BLASSOshD_INV   = zeros(m,m);
Mest_BLASSOshDOAS_INV= zeros(m,m);
Mest_ENHCE_INV       = zeros(m,m);

SNR = 15; % en dB

% =============== Hyper-parameters for estimators ========================
lambda_ridge   = 0.1;    % ridge penalty
lambda_lasso   = 0.05;   % lasso penalty
lasso_max_iter = 100;
rho_D          = 0.1;    % shrinkage intensity for BLasso-shD (0 <= rho_D <= 1)
K_band         = 5;      % bandwidth for banded Lasso (number of previous lags)

%                ** START Model 3: AR(1) covariance matrix
Ro = 0.3;
covariance_matrix_1 = zeros(m,m);
for ii = 1 : m
    for jj = 1 : m
        x = abs(ii - jj);
        covariance_matrix_1(ii,jj) = Ro^x;
    end
end
%                          END Model 3

R  = chol(covariance_matrix_1);
pp = randn(m, 1); % Target steering vector

for ii = 1:sizeMC
    
    % ---------- Secondary (training) data --------------------------------
    Noise_ref = sim_Kdist(m, N_ref, nu, R);  % m x N_ref
    
    %%%%%%%%%%%%%% SAMPLE COVARIANCE MATRIX (uncentered SCM) %%%%%%%%%%%%%
    S1       = Noise_ref * Noise_ref';
    Mest_SCM = S1 / N_ref;      % Sample covariance matrix (Σ_SCM)
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%% Centered SCM + OAS shrinkage (for LW, EN-HCE, BLasso-OAS) %%%
    Noise_c = Noise_ref - mean(Noise_ref, 2);   % center (m x N_ref)
    S       = (Noise_c * Noise_c') / N_ref;     % centered SCM
    
    p_lw    = m;
    mu_lw   = trace(S) / p_lw;                  % mean eigenvalue
    F_lw    = mu_lw * eye(p_lw);                % shrinkage target
    
    trace_S2 = trace(S*S);
    trace_S1 = trace(S);
    
    num_lw = (1 - 2/p_lw)*trace_S2 + trace_S1^2;
    den_lw = (N_ref + 1 - 2/p_lw) * (trace_S2 - (trace_S1^2)/p_lw);
    
    if den_lw <= 0
        shrinkage = 0;  % fallback (no shrinkage)
    else
        shrinkage = max(0, min(1, num_lw / den_lw));
    end
    
    % 5) LW/OAS covariance on SCM
    Mest_LW = shrinkage * F_lw + (1 - shrinkage) * S;   % covariance Σ_LW (LW / OAS)
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%%%%%% Common objects for Cholesky-based methods %%%%%%%%%%
    Nn = Noise_ref';
    X  = Nn(:, 1 : m-1);   % design matrix for regression (N_ref x (m-1))
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%%%%%% Cholesky OLS (baseline) %%%%%%%%%%%%%%%%%%%%%%%%%%%%
    T = eye(m,m);
    sigmaSquare = zeros(1, m);
    
    for t = 2 : m
        p = 1:t-1;    % full past (no banding for pure OLS)
        F_reg = X(:, p)' * X(:, p);
        A     = F_reg \ (X(:, p)' * Noise_ref(t, :)');
        s     = length(A);
        b     = 1:s;
        T(t, b) = -1*(A(:)');
        P = X(:, p)*(F_reg \ X(:, p)');
        e = (I - P)*Noise_ref(t, :)';
        sigmaSquare(t) = (e'*e) / (N_ref - (t-1));
    end
    
    % ----- OLS: original D (no shrinkage) -----
    sigma_diag_ols = [var(Noise_ref(1,:)) sigmaSquare(2:m)];
    DD             = diag(sigma_diag_ols);
    Mest_CHOLESKYOLS = T' * (DD \ T);   % Σ^{-1}_OLS (original)
    
    %%%%%%%%%%%%%%%%%% Ridge-regularized OLS (Cholesky) %%%%%%%%%%%%%%%%%%%
    T_ridge      = eye(m,m);
    sigma2_ridge = zeros(1, m);
    for t = 2:m
        p_idx  = 1:t-1;                          % full past
        F_r    = X(:, p_idx)' * X(:, p_idx);     % (t-1) x (t-1)
        y      = Noise_ref(t, :)';               % N_ref x 1
        
        % Ridge coefficients: (X'X + λI)^{-1} X'y
        A_ridge = (F_r + lambda_ridge * eye(size(F_r))) \ (X(:, p_idx)' * y);
        
        % Fill Cholesky factor row
        T_ridge(t, 1:t-1) = -A_ridge(:)';
        
        % Residuals and variance
        y_hat_ridge     = X(:, p_idx) * A_ridge;
        e_ridge         = y - y_hat_ridge;
        sigma2_ridge(t) = (e_ridge' * e_ridge) / (N_ref - (t-1));
    end
    sigma_diag_ridge    = [var(Noise_ref(1,:)) sigma2_ridge(2:m)];
    D_ridge             = diag(sigma_diag_ridge);
    Mest_RIDGE_INV      = T_ridge' * (D_ridge \ T_ridge);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%%%%%% LASSO-regularized OLS (Cholesky) %%%%%%%%%%%%%%%%%%%
    % (non-banded, full past)
    T_lasso      = eye(m,m);
    sigma2_lasso = zeros(1, m);
    for t = 2:m
        p_idx = 1:t-1;                % full past
        Xp    = X(:, p_idx);          % N_ref x (t-1)
        y     = Noise_ref(t, :)';     % N_ref x 1
        
        % Lasso coefficients via coordinate descent
        A_lasso = lasso_cd(Xp, y, lambda_lasso, lasso_max_iter);
        
        % Fill Cholesky factor row
        T_lasso(t, 1:t-1) = -A_lasso(:)';
        
        % Residuals and variance
        y_hat_lasso     = Xp * A_lasso;
        e_lasso         = y - y_hat_lasso;
        sigma2_lasso(t) = (e_lasso' * e_lasso) / max(1, (N_ref - (t-1)));
    end
    sigma_diag_lasso    = [var(Noise_ref(1,:)) sigma2_lasso(2:m)];
    D_lasso             = diag(sigma_diag_lasso);
    Mest_LASSO_INV      = T_lasso' * (D_lasso \ T_lasso);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%%%%%% 6 & 7) Banded Lasso + shrunk D %%%%%%%%%%%%%%%%%%%%%
    T_blasso      = eye(m,m);
    sigma2_blasso = zeros(1, m);
    
    for t = 2:m
        p_start = max(1, t-K_band);
        p_idx   = p_start : t-1;      % only last K_band predictors
        Xpb     = X(:, p_idx);        % N_ref x (#p_idx)
        y       = Noise_ref(t, :)';   % N_ref x 1
        
        % Lasso on local predictors
        A_blasso = lasso_cd(Xpb, y, lambda_lasso, lasso_max_iter);
        
        % Fill Cholesky row only at banded positions
        T_blasso(t, p_idx) = -A_blasso(:)';
        
        % Residuals and variance
        y_hat_blasso     = Xpb * A_blasso;
        e_blasso         = y - y_hat_blasso;
        sigma2_blasso(t) = (e_blasso' * e_blasso) / max(1, (N_ref - length(p_idx)));
    end
    
    sigma_diag_blasso = [var(Noise_ref(1,:)) sigma2_blasso(2:m)];
    mu_diag_blasso    = mean(sigma_diag_blasso);
    
    % --- 6) BLasso-shD: simple shrinkage rho_D on D ---
    sigma_diag_blasso_sh     = (1 - rho_D)*sigma_diag_blasso + rho_D*mu_diag_blasso;
    D_blasso_sh              = diag(sigma_diag_blasso_sh);
    Mest_BLASSOshD_INV       = T_blasso' * (D_blasso_sh \ T_blasso);
    
    % --- 7) BLasso-shD-OAS: OAS shrinkage 'shrinkage' on D ---
    sigma_diag_blasso_sh_OAS = (1 - shrinkage)*sigma_diag_blasso + shrinkage*mu_diag_blasso;
    D_blasso_sh_OAS          = diag(sigma_diag_blasso_sh_OAS);
    Mest_BLASSOshDOAS_INV    = T_blasso' * (D_blasso_sh_OAS \ T_blasso);
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    %%%%%%%%%%%%%%%%%% 8) EN-HCE: Elastic-Net-style Hybrid Covariance %%%%%
    % EN-HCE follows the hybrid covariance form:
    %   Σ_EN = (1 - ρ_OAS) S + ρ_OAS * μ I
    % where ρ_OAS is the OAS shrinkage coefficient (hybrid weight)
    % and μ = tr(S)/m is the mean eigenvalue of S.

    rho_OAS = max(0, min(1 - 1e-6, shrinkage));   % clip to [0, 1) for stability
    mu_EN   = trace(S) / m;                       % μ = tr(S)/p, here p = m

    % Elastic-net-style hybrid covariance (EN-HCE)
    Sigma_EN       = (1 - rho_OAS)*S + rho_OAS*mu_EN*eye(m);
    Mest_ENHCE_INV = inv(Sigma_EN);               % precision Σ_EN^{-1}
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    
    % ================== CUT under H0 (no target) =========================
    Noise_obs1 = sim_Kdist(m, 1, nu, R);
    
    Kelly_TRUE(ii)           = abs(Noise_obs1' * (covariance_matrix_1 \ Noise_obs1));       % Σ_TRUE
    Kelly_SCM(ii)            = abs(Noise_obs1' * (Mest_SCM \ Noise_obs1));                  % Σ_SCM
    Kelly_CHOLESKYOLS(ii)    = abs(Noise_obs1' * (Mest_CHOLESKYOLS * Noise_obs1));          % Σ^{-1}_OLS
    Kelly_RIDGE(ii)          = abs(Noise_obs1' * (Mest_RIDGE_INV * Noise_obs1));            % Σ^{-1}_Ridge
    Kelly_LASSO(ii)          = abs(Noise_obs1' * (Mest_LASSO_INV * Noise_obs1));            % Σ^{-1}_Lasso
    Kelly_LW(ii)             = abs(Noise_obs1' * (Mest_LW \ Noise_obs1));                   % Σ_LW
    Kelly_BLASSOshD(ii)      = abs(Noise_obs1' * (Mest_BLASSOshD_INV * Noise_obs1));        % Σ^{-1}_BLasso-shD
    Kelly_BLASSOshDOAS(ii)   = abs(Noise_obs1' * (Mest_BLASSOshDOAS_INV * Noise_obs1));     % Σ^{-1}_BLasso-shD-OAS
    Kelly_ENHCE(ii)          = abs(Noise_obs1' * (Mest_ENHCE_INV * Noise_obs1));            % Σ^{-1}_EN-HCE
    
    % ================== CUT under H1 (with target) =======================
    Target_level = 10^(SNR / 10) / abs(pp' * (covariance_matrix_1 \ pp));
    Noise        = Noise_obs1 + (sqrt(Target_level) * pp);
    
    cellule_TRUE(ii)         = abs(Noise' * (covariance_matrix_1 \ Noise));
    cellule_SCM(ii)          = abs(Noise' * (Mest_SCM \ Noise));
    cellule_CHOLESKYOLS(ii)  = abs(Noise' * (Mest_CHOLESKYOLS * Noise));
    cellule_RIDGE(ii)        = abs(Noise' * (Mest_RIDGE_INV * Noise));
    cellule_LASSO(ii)        = abs(Noise' * (Mest_LASSO_INV * Noise));
    cellule_LW(ii)           = abs(Noise' * (Mest_LW \ Noise));
    cellule_BLASSOshD(ii)    = abs(Noise' * (Mest_BLASSOshD_INV * Noise));
    cellule_BLASSOshDOAS(ii) = abs(Noise' * (Mest_BLASSOshDOAS_INV * Noise));
    cellule_ENHCE(ii)        = abs(Noise' * (Mest_ENHCE_INV * Noise));
    
    ii   % progress display
end

% ================== ROC & AUC ===========================================
f_TRUE_PFA        = sort(Kelly_TRUE(:),        1, 'descend');
N1                = length(f_TRUE_PFA);
Pfa_TRUE          = (1 : N1) / N1;
f_TRUE_PD         = sort(cellule_TRUE(:),        1, 'descend');

f_SCM_PFA         = sort(Kelly_SCM(:),         1, 'descend');
Pfa_SCM           = (1 : N1) / N1;
f_SCM_PD          = sort(cellule_SCM(:),       1, 'descend');

f_CHOLESKYOLS_PFA = sort(Kelly_CHOLESKYOLS(:), 1, 'descend');
Pfa_CHOLESKYOLS   = (1 : N1) / N1;
f_CHOLESKYOLS_PD  = sort(cellule_CHOLESKYOLS(:), 1, 'descend');

f_RIDGE_PFA       = sort(Kelly_RIDGE(:), 1, 'descend');
Pfa_RIDGE         = (1 : N1) / N1;
f_RIDGE_PD        = sort(cellule_RIDGE(:), 1, 'descend');

f_LASSO_PFA       = sort(Kelly_LASSO(:), 1, 'descend');
Pfa_LASSO         = (1 : N1) / N1;
f_LASSO_PD        = sort(cellule_LASSO(:), 1, 'descend');

f_LW_PFA          = sort(Kelly_LW(:), 1, 'descend');
Pfa_LW            = (1 : N1) / N1;
f_LW_PD           = sort(cellule_LW(:), 1, 'descend');

f_BLASSOshD_PFA      = sort(Kelly_BLASSOshD(:), 1, 'descend');
Pfa_BLASSOshD        = (1 : N1) / N1;
f_BLASSOshD_PD       = sort(cellule_BLASSOshD(:), 1, 'descend');

f_BLASSOshDOAS_PFA   = sort(Kelly_BLASSOshDOAS(:), 1, 'descend');
Pfa_BLASSOshDOAS     = (1 : N1) / N1;
f_BLASSOshDOAS_PD    = sort(cellule_BLASSOshDOAS(:), 1, 'descend');

f_ENHCE_PFA          = sort(Kelly_ENHCE(:), 1, 'descend');
Pfa_ENHCE            = (1 : N1) / N1;
f_ENHCE_PD           = sort(cellule_ENHCE(:), 1, 'descend');

Probability_detection_TRUE         = zeros(N1,1);
Probability_detection_SCM          = zeros(N1,1);
Probability_detection_CHOLESKYOLS  = zeros(N1,1);
Probability_detection_RIDGE        = zeros(N1,1);
Probability_detection_LASSO        = zeros(N1,1);
Probability_detection_LW           = zeros(N1,1);
Probability_detection_BLASSOshD    = zeros(N1,1);
Probability_detection_BLASSOshDOAS = zeros(N1,1);
Probability_detection_ENHCE        = zeros(N1,1);

for kk = 1 : length(f_TRUE_PFA)
    lambda_TRUE         = f_TRUE_PFA(kk);
    lambda_SCM          = f_SCM_PFA(kk);
    lambda_CHOLESKYOLS  = f_CHOLESKYOLS_PFA(kk);
    lambda_RIDGE        = f_RIDGE_PFA(kk);
    lambda_LASSO        = f_LASSO_PFA(kk);
    lambda_LW           = f_LW_PFA(kk);
    lambda_BLASSOshD    = f_BLASSOshD_PFA(kk);
    lambda_BLASSOshDOAS = f_BLASSOshDOAS_PFA(kk);
    lambda_ENHCE        = f_ENHCE_PFA(kk);
    
    exceed_TRUE         = find(f_TRUE_PD         >= lambda_TRUE);
    exceed_SCM          = find(f_SCM_PD          >= lambda_SCM);
    exceed_CHOLESKYOLS  = find(f_CHOLESKYOLS_PD  >= lambda_CHOLESKYOLS);
    exceed_RIDGE        = find(f_RIDGE_PD        >= lambda_RIDGE);
    exceed_LASSO        = find(f_LASSO_PD        >= lambda_LASSO);
    exceed_LW           = find(f_LW_PD           >= lambda_LW);
    exceed_BLASSOshD    = find(f_BLASSOshD_PD    >= lambda_BLASSOshD);
    exceed_BLASSOshDOAS = find(f_BLASSOshDOAS_PD >= lambda_BLASSOshDOAS);
    exceed_ENHCE        = find(f_ENHCE_PD        >= lambda_ENHCE);
    
    Probability_detection_TRUE(kk)         = length(exceed_TRUE)         / length(f_TRUE_PD);
    Probability_detection_SCM(kk)          = length(exceed_SCM)          / length(f_SCM_PD);
    Probability_detection_CHOLESKYOLS(kk)  = length(exceed_CHOLESKYOLS)  / length(f_CHOLESKYOLS_PD);
    Probability_detection_RIDGE(kk)        = length(exceed_RIDGE)        / length(f_RIDGE_PD);
    Probability_detection_LASSO(kk)        = length(exceed_LASSO)        / length(f_LASSO_PD);
    Probability_detection_LW(kk)           = length(exceed_LW)           / length(f_LW_PD);
    Probability_detection_BLASSOshD(kk)    = length(exceed_BLASSOshD)    / length(f_BLASSOshD_PD);
    Probability_detection_BLASSOshDOAS(kk) = length(exceed_BLASSOshDOAS) / length(f_BLASSOshDOAS_PD);
    Probability_detection_ENHCE(kk)        = length(exceed_ENHCE)        / length(f_ENHCE_PD);
end

AUC0 = trapz(Pfa_TRUE(:)',         Probability_detection_TRUE(:)')
AUC1 = trapz(Pfa_SCM(:)',          Probability_detection_SCM(:)')
AUC2 = trapz(Pfa_CHOLESKYOLS(:)',  Probability_detection_CHOLESKYOLS(:)')
AUC3 = trapz(Pfa_RIDGE(:)',        Probability_detection_RIDGE(:)')
AUC4 = trapz(Pfa_LASSO(:)',        Probability_detection_LASSO(:)')
AUC5 = trapz(Pfa_LW(:)',           Probability_detection_LW(:)')
AUC6 = trapz(Pfa_BLASSOshD(:)',    Probability_detection_BLASSOshD(:)')
AUC7 = trapz(Pfa_BLASSOshDOAS(:)', Probability_detection_BLASSOshDOAS(:)')
AUC8 = trapz(Pfa_ENHCE(:)',        Probability_detection_ENHCE(:)')

% ================== Plots ===============================================
%% Main ROC
figure
hold on

plot(Pfa_TRUE,         Probability_detection_TRUE,         'LineWidth', 3, 'Color', [1 0 0]);         % red
plot(Pfa_SCM,          Probability_detection_SCM,          'LineWidth', 3, 'Color', [0 0.45 0.95]);   % bright blue
plot(Pfa_CHOLESKYOLS,  Probability_detection_CHOLESKYOLS,  'LineWidth', 3, 'Color', [0.2 0.8 0.2]);   % bright green
plot(Pfa_RIDGE,        Probability_detection_RIDGE,        'LineWidth', 3, 'Color', [1 0.5 0.5]);     % light red
plot(Pfa_LASSO,        Probability_detection_LASSO,        'LineWidth', 3, 'Color', [0.6 0.4 1]);     % lavender
plot(Pfa_LW,           Probability_detection_LW,           'LineWidth', 3, 'Color', [0 0.9 0.7]);     % mint green
plot(Pfa_BLASSOshD,    Probability_detection_BLASSOshD,    'LineWidth', 3, 'Color', [0.5 0.5 0.1]);   % dark olive
plot(Pfa_BLASSOshDOAS, Probability_detection_BLASSOshDOAS, 'LineWidth', 3, 'Color', [1 0.5 0]);      % orange
plot(Pfa_ENHCE,        Probability_detection_ENHCE,        'LineWidth', 3, 'Color', [1 1 0]);  % yellow

xlabel('P_{fa}')
ylabel('P_{d}')
legend('\Sigma_{TRUE}', '\Sigma_{SCM}', '\Sigma_{OLS}', ...
       '\Sigma_{Ridge}', '\Sigma_{Lasso}', ...
       '\Sigma_{LW-OAS}', '\Sigma_{BLasso-shD}', '\Sigma_{BLasso-shD-OAS}', ...
       '\Sigma_{EN-HCE}', ...
       'Location','northoutside');
grid on

%% Zoom region (same colors, semilog-x)
figure
axes('position',[.42 .177 .46 .46])
box on
hold on

indexOfInterest = (Pfa_TRUE <= 0.1) & (Pfa_TRUE >= 1e-5); % low Pfa region

semilogx(Pfa_TRUE(indexOfInterest),         Probability_detection_TRUE(indexOfInterest),         'LineWidth', 3, 'Color', [1 0 0]);         % red
semilogx(Pfa_SCM(indexOfInterest),          Probability_detection_SCM(indexOfInterest),          'LineWidth', 3, 'Color', [0 0.45 0.95]);   % bright blue
semilogx(Pfa_CHOLESKYOLS(indexOfInterest),  Probability_detection_CHOLESKYOLS(indexOfInterest),  'LineWidth', 3, 'Color', [0.2 0.8 0.2]);   % bright green
semilogx(Pfa_RIDGE(indexOfInterest),        Probability_detection_RIDGE(indexOfInterest),        'LineWidth', 3, 'Color', [1 0.5 0.5]);     % light red
semilogx(Pfa_LASSO(indexOfInterest),        Probability_detection_LASSO(indexOfInterest),        'LineWidth', 3, 'Color', [0.6 0.4 1]);     % lavender
semilogx(Pfa_LW(indexOfInterest),           Probability_detection_LW(indexOfInterest),           'LineWidth', 3, 'Color', [0 0.9 0.7]);     % mint green
semilogx(Pfa_BLASSOshD(indexOfInterest),    Probability_detection_BLASSOshD(indexOfInterest),    'LineWidth', 3, 'Color', [0.5 0.5 0.1]);   % dark olive
semilogx(Pfa_BLASSOshDOAS(indexOfInterest), Probability_detection_BLASSOshDOAS(indexOfInterest), 'LineWidth', 3, 'Color', [1 0.5 0]);      % orange
semilogx(Pfa_ENHCE(indexOfInterest),        Probability_detection_ENHCE(indexOfInterest),        'LineWidth', 3, 'Color', [1 1 0]);  % yellow

axis tight
grid on

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%% Helper function: LASSO CD %%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function beta = lasso_cd(X, y, lambda, maxIter)
% Simple coordinate descent Lasso:
%   min_beta  0.5*||y - X*beta||^2 + lambda * ||beta||_1
%
% X: N x p
% y: N x 1
% lambda: regularization parameter (scalar)
% maxIter: number of iterations

[N, p] = size(X);
beta = zeros(p,1);

for it = 1:maxIter
    for j = 1:p
        % Compute partial residual excluding feature j
        r_j = y - X*beta + X(:,j)*beta(j);
        rho = X(:,j)' * r_j;
        z   = X(:,j)' * X(:,j);
        
        % Soft-thresholding
        if rho < -lambda
            beta(j) = (rho + lambda) / z;
        elseif rho > lambda
            beta(j) = (rho - lambda) / z;
        else
            beta(j) = 0;
        end
    end
end
end
