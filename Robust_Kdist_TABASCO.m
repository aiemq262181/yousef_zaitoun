%%%ROBUST_KDIST_ANMF_TABASCO.M%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MONTE-CARLO SIMULATION (ROBUST METHODS + t-dist-2 shrink + TABASCO)
% DETECTOR: ANMF / ACE
%
% Methods:
%   0) TRUE
%   1) FP (Tyler)
%   2) FP-OAS   : compute rho_OAS from SCM, then shrink FP covariance
%   3) FP-OAS2  : compute rho_OAS from FP,  then shrink FP covariance
%   4) HUBER
%   5) STUDENT-t (no shrink)
%   6) t-dist-2 shrink (Student-t + optimal shrinkage, trace-normalized)
%   7) TABASCO-SCM (paper-style: base=SCM, select (k,beta) via Ell2)
%   8) TABASCO-FP  (robust extension: base=FP,  select (k,beta) via SCM/Ell2)
%
% NEW: taper_type can now be:
%   'band' | 'linear' | 'sinc' | 'exp' | 'exp_wl' | 'corr'
%
% NOTE: 'corr' depends on Noise_ref -> W_list MUST be rebuilt inside MC loop.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear; close all; clc; warning off

sizeMC = 10000;
m      = 100;
N_ref  = 30;
nu     = 0.1;

% ================== ANMF statistics (H0) ================================
ANMF_TRUE   = zeros(sizeMC,1);
ANMF_FP     = zeros(sizeMC,1);
%ANMF_FPOAS  = zeros(sizeMC,1);
%ANMF_FPOAS2 = zeros(sizeMC,1);
%ANMF_HUB    = zeros(sizeMC,1);
%ANMF_STU    = zeros(sizeMC,1);
%ANMF_TSHR   = zeros(sizeMC,1);
ANMF_TAB_SCM= zeros(sizeMC,1);   % NEW
ANMF_TAB_FP = zeros(sizeMC,1);   % NEW

% ================== ANMF statistics (H1) ================================
cellule_TRUE   = zeros(sizeMC,1);
cellule_FP     = zeros(sizeMC,1);
%cellule_FPOAS  = zeros(sizeMC,1);
%cellule_FPOAS2 = zeros(sizeMC,1);
%cellule_HUB    = zeros(sizeMC,1);
%cellule_STU    = zeros(sizeMC,1);
%cellule_TSHR   = zeros(sizeMC,1);
cellule_TAB_SCM= zeros(sizeMC,1); % NEW
cellule_TAB_FP = zeros(sizeMC,1); % NEW

% ================== Covariance storages ================================
Mest_FP     = zeros(m,m);
%Mest_FPOAS  = zeros(m,m);
%Mest_FPOAS2 = zeros(m,m);
%Mest_HUB    = zeros(m,m);
%Mest_STU    = zeros(m,m);
%Mest_TSHR   = zeros(m,m);
Mest_TAB_SCM= zeros(m,m);  % NEW
Mest_TAB_FP = zeros(m,m);  % NEW

SNR = 10; % dB

% =============== Hyper-parameters =======================================
% rho_shrink   = 0.3;   % fixed rho for SFP
% huber_c      = 1.5;
% huber_tol    = 1e-4;
% huber_max_it = 50;
% 
% nu_student   = 1;     % Student-t DoF for estimator
% stu_tol      = 1e-4;
% stu_max_it   = 50;

% --- Tyler FP parameters ---
tol_FP     = 1e-6;
maxIter_FP = 100;
eps_reg    = 1e-8;

% ================== TABASCO taper bank ==================================
% Choose taper type:
%   'band' | 'linear' | 'sinc' | 'exp' |'sig' (index-based)
%   'exp_wl'                         (wavelength-based)
%   'corr'                           (data-driven correlation taper)

taper_type = 'sig';   % <<< change to 'corr' if you want correlation weight

% --- Synthetic wavelengths for MC (only used by exp_wl) ---
lambda = linspace(0.4, 2.5, m)';   % micrometers

% --- Candidate parameters ---
k_list     = [1:25, 30, 40, 60, m];       % index-based
tau_list   = linspace(0.01, 0.25, 25);    % exp_wl
alpha_list = linspace(0.5, 6, 25);        % corr strength (NEW)

% --- Build W_list depending on taper_type ---
if strcmpi(taper_type,'exp_wl')
    W_list = build_taper_bank(m, tau_list, taper_type, lambda);
    V_list = cell(size(W_list));
    for kk = 1:numel(W_list)
        V_list{kk} = sqrt(max(W_list{kk},0));
    end

elseif ismember(lower(taper_type), {'band','linear','sinc','exp','sig','wendland'})
    W_list = build_taper_bank(m, k_list, taper_type, []);
    V_list = cell(size(W_list));
    for kk = 1:numel(W_list)
        V_list{kk} = sqrt(max(W_list{kk},0));
    end

elseif strcmpi(taper_type,'corr')
    % corr depends on Noise_ref => build inside the MC loop
    W_list = [];
    V_list = [];
else
    error('Unknown taper_type: %s', taper_type);
end

%================== Model covariance matrix ======================

%                ** START Model 1: Identity covariance matrix
 %covariance_matrix_1 = eye(m);
%                           END Model 1


%================== Model 2: AR(1) covariance matrix ======================
 % Ro = 0.3;
 %    covariance_matrix_1 = zeros(m,m);
 %    for ii = 1:m
 %        for jj = 1:m
 %        covariance_matrix_1(ii,jj) = Ro^abs(ii-jj);
 %        end
 %    end
%                           END Model 2

    %** START Model 3: Triangular matrix (By Bickel and Levina)
 k = floor(m);
  for ii = 1 : m
     for  jj = 1 : m
       covariance_matrix_1(ii,jj) = max((1 - ((abs(ii - jj))/k)), 0);
    end
 end
% %                          END Model 3



R  = chol(covariance_matrix_1);
pp = randn(m,1); % Target steering vector

for ii = 1:sizeMC

    % ---------- Secondary (training) data --------------------------------
    Noise_ref = sim_Kdist(m, N_ref, nu, R);  % m x N_ref

    % ---------- SCM -------------------------------------------------------
    Xc_ref = Noise_ref - mean(Noise_ref,2);
    S_scm = (Xc_ref*Xc_ref')/(N_ref-1);
    S_scm = S_scm * (m / max(real(trace(S_scm)),1e-12)); % trace=m

    % ================== NEW: CORR taper built per Monte-Carlo run =========
    if strcmpi(taper_type,'corr')
        W_list = build_corr_taper_bank(Noise_ref, alpha_list);
        V_list = cell(size(W_list));
        for kk = 1:numel(W_list)
            V_list{kk} = sqrt(max(W_list{kk},0));
        end
    end

    %%%%%%%%%%%%%%%%%% Fixed point estimator (Tyler FP) %%%%%%%%%%%%%%%%%%%
    Mest_FP = eye(m);
    converg = 1;
    it_fp   = 0;

    while (converg > tol_FP && it_fp < maxIter_FP)
        A_prev = Mest_FP;

        Minv = inv(Mest_FP + eps_reg*eye(m));

        acc = zeros(m);
        for k = 1:N_ref
            xk    = Noise_ref(:,k);
            denom = real(xk'*(Minv*xk));
            acc   = acc + (xk*xk')/max(denom,1e-12);
        end

        Mest_FP = (m/N_ref)*acc;
        Mest_FP = Mest_FP * (m / max(real(trace(Mest_FP)),1e-12)); % trace=m

        converg = norm(Mest_FP - A_prev,'fro') / max(norm(A_prev,'fro'),1e-12);
        it_fp   = it_fp + 1;
    end

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % FP-OAS: rho from SCM, shrink FP
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % p = m; N = N_ref;
    % 
    % trS_scm  = real(trace(S_scm));
    % trS2_scm = real(trace(S_scm*S_scm));
    % num = (1 - 2/p)*trS2_scm + trS_scm^2;
    % den = (N + 1 - 2/p) * (trS2_scm - (trS_scm^2)/p);
    % 
    % if den <= 0
    %     rho_oas = 0;
    % else
    %     rho_oas = max(0, min(1, num/den));
    % end
    % 
    % mu_fp = real(trace(Mest_FP))/p;
    % F_fp  = mu_fp * eye(p);
    % 
    % Mest_FPOAS = (1-rho_oas)*Mest_FP + rho_oas*F_fp;
    % Mest_FPOAS = Mest_FPOAS * (m / max(real(trace(Mest_FPOAS)),1e-12)); % trace=m

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % FP-OAS2: rho from FP, shrink FP
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % trS_fp  = real(trace(Mest_FP));
    % trS2_fp = real(trace(Mest_FP*Mest_FP));
    % num2 = (1 - 2/p)*trS2_fp + trS_fp^2;
    % den2 = (N + 1 - 2/p) * (trS2_fp - (trS_fp^2)/p);
    % 
    % if den2 <= 0
    %     rho_oas2 = 0;
    % else
    %     rho_oas2 = max(0, min(1, num2/den2));
    % end
    % 
    % mu_fp2 = real(trace(Mest_FP))/p;
    % F_fp2  = mu_fp2 * eye(p);
    % 
    % Mest_FPOAS2 = (1-rho_oas2)*Mest_FP + rho_oas2*F_fp2;
    % Mest_FPOAS2 = Mest_FPOAS2 * (m / max(real(trace(Mest_FPOAS2)),1e-12)); % trace=m

    %%%%%%%%%%%%%%%%%% Huber Estimator %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %Mest_HUB = huber_cov(Noise_ref, huber_c, huber_tol, huber_max_it);

    %%%%%%%%%%%%%%%%%% Student-t Estimator %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %Mest_STU = student_cov(Noise_ref, nu_student, stu_tol, stu_max_it);

    %%%%%%%%%%%%%%%%%% t-dist-2 shrink (optimal shrink) %%%%%%%%%%%%%%%%%%
    %Mest_TSHR = tdist2_shrink_cov(Noise_ref, nu_student, stu_tol, stu_max_it);

    %%%%%%%%%%%%%%%%%% TABASCO-SCM (paper-style) %%%%%%%%%%%%%%%%%%%%%%%%%
    [Mest_TAB_SCM, beta_tab_scm, idx_tab_scm] = tabasco_from_base(S_scm,  S_scm, Noise_ref, W_list, V_list, 'ell2');
    Mest_TAB_SCM = Mest_TAB_SCM * (m / max(real(trace(Mest_TAB_SCM)),1e-12)); % trace=m

    %%%%%%%%%%%%%%%%%% TABASCO-FP (robust extension) %%%%%%%%%%%%%%%%%%%%%
    [Mest_TAB_FP,  beta_tab_fp,  idx_tab_fp ] = tabasco_from_base(Mest_FP, S_scm, Noise_ref, W_list, V_list, 'ell2');
    Mest_TAB_FP  = Mest_TAB_FP * (m / max(real(trace(Mest_TAB_FP)),1e-12)); % trace=m

    % ================== CUT under H0 (no target) =========================
    Noise_obs1 = sim_Kdist(m, 1, nu, R);

    ANMF_TRUE(ii)    = anmf_stat(pp, Noise_obs1, covariance_matrix_1);
    ANMF_FP(ii)      = anmf_stat(pp, Noise_obs1, Mest_FP);
    % ANMF_FPOAS(ii)   = anmf_stat(pp, Noise_obs1, Mest_FPOAS);
    % ANMF_FPOAS2(ii)  = anmf_stat(pp, Noise_obs1, Mest_FPOAS2);
    % ANMF_HUB(ii)     = anmf_stat(pp, Noise_obs1, Mest_HUB);
    % ANMF_STU(ii)     = anmf_stat(pp, Noise_obs1, Mest_STU);
    % ANMF_TSHR(ii)    = anmf_stat(pp, Noise_obs1, Mest_TSHR);
    ANMF_TAB_SCM(ii) = anmf_stat(pp, Noise_obs1, Mest_TAB_SCM);
    ANMF_TAB_FP(ii)  = anmf_stat(pp, Noise_obs1, Mest_TAB_FP);

    % ================== CUT under H1 (with target) =======================
    Target_level = 10^(SNR/10) / max(abs(pp'*(covariance_matrix_1\pp)),1e-12);
    Noise = Noise_obs1 + (sqrt(Target_level)*pp);

    cellule_TRUE(ii)    = anmf_stat(pp, Noise, covariance_matrix_1);
    cellule_FP(ii)      = anmf_stat(pp, Noise, Mest_FP);
    % cellule_FPOAS(ii)   = anmf_stat(pp, Noise, Mest_FPOAS);
    % cellule_FPOAS2(ii)  = anmf_stat(pp, Noise, Mest_FPOAS2);
    % cellule_HUB(ii)     = anmf_stat(pp, Noise, Mest_HUB);
    % cellule_STU(ii)     = anmf_stat(pp, Noise, Mest_STU);
    % cellule_TSHR(ii)    = anmf_stat(pp, Noise, Mest_TSHR);
    cellule_TAB_SCM(ii) = anmf_stat(pp, Noise, Mest_TAB_SCM);
    cellule_TAB_FP(ii)  = anmf_stat(pp, Noise, Mest_TAB_FP);

    ii
end

% ================== ROC & AUC ===========================================
[PD_TRUE,    Pfa_TRUE ]   = roc_from_scores(ANMF_TRUE,    cellule_TRUE);
[PD_FP,      Pfa_FP   ]   = roc_from_scores(ANMF_FP,      cellule_FP);
% [PD_FPOAS,   Pfa_FPOAS]   = roc_from_scores(ANMF_FPOAS,   cellule_FPOAS);
% [PD_FPOAS2,  Pfa_FPOAS2]  = roc_from_scores(ANMF_FPOAS2,  cellule_FPOAS2);
% [PD_HUB,     Pfa_HUB  ]   = roc_from_scores(ANMF_HUB,     cellule_HUB);
% [PD_STU,     Pfa_STU  ]   = roc_from_scores(ANMF_STU,     cellule_STU);
% [PD_TSHR,    Pfa_TSHR ]   = roc_from_scores(ANMF_TSHR,    cellule_TSHR);
[PD_TAB_SCM, Pfa_TAB_SCM] = roc_from_scores(ANMF_TAB_SCM, cellule_TAB_SCM);
[PD_TAB_FP,  Pfa_TAB_FP ] = roc_from_scores(ANMF_TAB_FP,  cellule_TAB_FP);

AUC0 = trapz(Pfa_TRUE(:)',    PD_TRUE(:)')
AUC1 = trapz(Pfa_FP(:)',      PD_FP(:)')
% AUC2 = trapz(Pfa_FPOAS(:)',   PD_FPOAS(:)')
% AUC3 = trapz(Pfa_FPOAS2(:)',  PD_FPOAS2(:)')
% AUC4 = trapz(Pfa_HUB(:)',     PD_HUB(:)')
% AUC5 = trapz(Pfa_STU(:)',     PD_STU(:)')
% AUC6 = trapz(Pfa_TSHR(:)',    PD_TSHR(:)')
AUC7 = trapz(Pfa_TAB_SCM(:)', PD_TAB_SCM(:)')
AUC8 = trapz(Pfa_TAB_FP(:)',  PD_TAB_FP(:)')

% ================== Colors ==============================================
col_red     = [1 0 0];        % TRUE
col_black   = [0 0 0];        % FP
% col_yellow  = [1 0.85 0];     % FP-OAS
% col_magenta = [1 0 1];        % FP-OAS2
% col_blue    = [0 0.45 0.9];   % Huber
% col_dblue   = [0 0.2 0.6];    % Student-t
% col_green   = [0 0.6 0.2];    % t-dist-2 shrink
col_purple  = [0.6 0 1];      % TABASCO-SCM
col_cyan    = [0 0.8 0.8];    % TABASCO-FP

% ================== Plots ===============================================
figure; hold on
plot(Pfa_TRUE,     PD_TRUE,     'LineWidth',3,'Color',col_red);
plot(Pfa_FP,       PD_FP,       'LineWidth',3,'Color',col_black);
% plot(Pfa_FPOAS,    PD_FPOAS,    'LineWidth',3,'Color',col_yellow);
% plot(Pfa_FPOAS2,   PD_FPOAS2,   'LineWidth',3,'Color',col_magenta);
% plot(Pfa_HUB,      PD_HUB,      'LineWidth',3,'Color',col_blue);
% plot(Pfa_STU,      PD_STU,      'LineWidth',3,'Color',col_dblue);
% plot(Pfa_TSHR,     PD_TSHR,     'LineWidth',3,'Color',col_green);
plot(Pfa_TAB_SCM,  PD_TAB_SCM,  'LineWidth',3,'Color',col_purple);
plot(Pfa_TAB_FP,   PD_TAB_FP,   'LineWidth',3,'Color',col_cyan);
xlabel('P_{fa}'); ylabel('P_{d}');
legend('\Sigma_{TRUE}','\Sigma_{FP}', ...
       '\Sigma_{TABASCO-SCM}','\Sigma_{TABASCO-FP}', ...
       'Location','northoutside');
grid on

figure
axes('position',[.42 .177 .46 .46]); box on; hold on
idx = (Pfa_TRUE <= 0.1) & (Pfa_TRUE >= 1e-5);
semilogx(Pfa_TRUE(idx),     PD_TRUE(idx),     'LineWidth',3,'Color',col_red);
semilogx(Pfa_FP(idx),       PD_FP(idx),       'LineWidth',3,'Color',col_black);
% semilogx(Pfa_FPOAS(idx),    PD_FPOAS(idx),    'LineWidth',3,'Color',col_yellow);
% semilogx(Pfa_FPOAS2(idx),   PD_FPOAS2(idx),   'LineWidth',3,'Color',col_magenta);
% semilogx(Pfa_HUB(idx),      PD_HUB(idx),      'LineWidth',3,'Color',col_blue);
% semilogx(Pfa_STU(idx),      PD_STU(idx),      'LineWidth',3,'Color',col_dblue);
% semilogx(Pfa_TSHR(idx),     PD_TSHR(idx),     'LineWidth',3,'Color',col_green);
semilogx(Pfa_TAB_SCM(idx),  PD_TAB_SCM(idx),  'LineWidth',3,'Color',col_purple);
semilogx(Pfa_TAB_FP(idx),   PD_TAB_FP(idx),   'LineWidth',3,'Color',col_cyan);
set(gca,'XScale','log'); axis tight; grid on

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%% Helper functions %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function val = anmf_stat(p, x, Sigma)
num = abs(p' * (Sigma \ x))^2;
den = real(p' * (Sigma \ p)) * real(x' * (Sigma \ x));
val = num / den;
end

function [PD, Pfa] = roc_from_scores(scores_H0, scores_H1)
th  = sort(scores_H0(:),'descend');
N   = numel(th);
Pfa = (1:N)'/N;
s1  = scores_H1(:);
PD  = zeros(N,1);
for k = 1:N
    PD(k) = nnz(s1 >= th(k)) / numel(s1);
end
end

function W_list = build_corr_taper_bank(Xref, alpha_list)
% CORR taper bank from empirical |correlation|:
%   1) estimate correlation C from Xref
%   2) A = |C|
%   3) W(a) = exp(-a*(1 - A)), for each a in alpha_list

    p = size(Xref,1);
    n = size(Xref,2);

    Xc = Xref - mean(Xref,2);
    S  = (Xc*Xc') / max(1,n-1);

    d  = sqrt(max(diag(S), 1e-12));
    C  = S ./ (d*d');
    C  = max(min(C,1),-1);

    A = abs(C);
    A(1:p+1:end) = 1;

    W_list = cell(numel(alpha_list),1);
    for t = 1:numel(alpha_list)
        a = alpha_list(t);
        W = exp(-a*(1 - A));
        W(1:p+1:end) = 1;
        W = (W + W')/2;
        %W = W + 1e-12*eye(p);
        W_list{t} = W;
    end
end

function W_list = build_taper_bank(p, k_list, type, lambda)

    if nargin < 4, lambda = []; end
    type = lower(type);

    W_list = cell(numel(k_list),1);

    if strcmp(type,'exp_wl')
        if isempty(lambda) || numel(lambda) ~= p
            error('For type="exp_wl", provide lambda as p-by-1 wavelength vector.');
        end
        lambda = lambda(:);
        Dwl = abs(lambda - lambda.');
    end

    for t = 1:numel(k_list)
        k = k_list(t);

        switch type
            case 'band'
                if k >= p
                    W = ones(p);
                else
                    W = toeplitz([ones(1,k), zeros(1,p-k)]);
                end

            case 'linear'
                if k >= p
                    W = ones(p);
                else
                    if mod(k,2)
                        k = k + 1;
                    end
                    W = toeplitz([ones(1,k/2+1), ...
                                  2*(1-((k/2+1):(k-1))/k), ...
                                  zeros(1,p-k)]);
                end

            case 'sinc'
                W = zeros(p);
                for i = 1:p
                    for j = 1:p
                        d = abs(i-j);
                        W(i,j) = 0.5*(1 + sinc(d/max(k,1)));
                    end
                end

            case 'exp'
                W = zeros(p);
                for i = 1:p
                    for j = 1:p
                        d = abs(i-j);
                        W(i,j) = exp(-d/k);
                    end
                end

            case 'sig'
                W = zeros(p);
                for i = 1:p
                    for j = 1:p
                        d = abs(i-j);
                        W(i,j) = (1+exp(-12)) ./ (1 + exp(4*((d/k)-3)));
                    end
                end

            case 'exp_wl'
                tau = max(k,1e-12);
                W = exp(-Dwl/tau);

            case 'wendland'
                % Wendland compactly supported taper:
                % W_ij = (1 - d/k)_+^4 * (1 + 4 d/k)
                % where d = |i-j|
                W = zeros(p);
                

                for i = 1:p
                    for j = 1:p
                        d = abs(i-j);
                        r = d / k;

                        if r <= 1
                            W(i,j) = (1 - r)^5 * (8*r^2+5*r+1); %* (35*r^2+18*r+3);
                        else
                            W(i,j) = 0;
                        end
                    end
                end
            

            otherwise
                error('Unknown taper type: %s', type);
        end

        W(1:p+1:end) = 1;
        W = max(W,0);
        W_list{t} = W;
    end
end

function [Sigma_out, beta_best, idx_best] = tabasco_from_base(Sigma_base, SCM_ref, Xref, W_list, V_list, method)
% Sigma_base : matrix used in final estimator (SCM or FP)
% SCM_ref    : SCM used for TABASCO statistics, as in reference logic
% Xref       : p x n data matrix
% W_list     : candidate taper/band matrices
% V_list     : usually sqrt(W_list)
% method     : 'ell1' or 'ell2'

    if nargin < 6 || isempty(method)
        method = 'ell2';
    end

    p = size(Sigma_base,1);
    n = size(Xref,2);

    eta_base = real(trace(Sigma_base))/p;

    % Reference functions expect n x p
    X = Xref.';

    % Mean unknown in your simulation
    Xc = bsxfun(@minus, X, mean(X,1));

    isrealX  = isreal(Xc);
    mu_known = false;

    trS = real(trace(SCM_ref));
    eta = trS/p;
    d_S = real(diag(SCM_ref));

    % ===== Reference global statistics =====
    if strcmpi(method,'ell1')
        [SSCM,~,d] = SpatialSCM(X,false);
        d_SSCM = diag(SSCM);
        gam = sphericity_ell1(norm(SSCM,'fro')^2, 1, n, p, d, isrealX);
        kappa = elliptical_kurtosis(Xc);   % can still compute, but ell1 does not use it in gamma
    else
        kappa = elliptical_kurtosis(Xc);
        gam = sphericity_ell2(norm(SCM_ref,'fro')^2, trS^2, trS, n, p, kappa, mu_known, isrealX);
    end

    risk_best = inf;
    beta_best = 1;
    idx_best  = 1;

    if mu_known
        c = 1;
    else
        c = n/(n-1);
    end

    for kk = 1:numel(W_list)
        W = W_list{kk};
        V = V_list{kk};

         %W = (W + W')/2;
         %V = (V + V')/2;

        trDsW2 = d_S' * (W.*W) * d_S;

        if strcmpi(method,'ell1')
            gam_W = sphericity_ell1(norm(W.*SSCM,'fro')^2, ...
                                    d_SSCM'*(W.*W)*d_SSCM, ...
                                    n, p, d, isrealX);

            gam_V = sphericity_ell1(norm(V.*SSCM,'fro')^2, ...
                                    d_SSCM'*(V.*V)*d_SSCM, ...
                                    n, p, d, isrealX);
        else
            gam_W = sphericity_ell2(norm(W.*SCM_ref,'fro')^2, ...
                                    trDsW2, trS, n, p, kappa, mu_known, isrealX);

            gam_V = sphericity_ell2(norm(V.*SCM_ref,'fro')^2, ...
                                    d_S'*(V.*V)*d_S, trS, n, p, kappa, mu_known, isrealX);
        end

        num  = n * (gam_V - 1);
        den1 = n * (gam_W - 1);

        if isrealX
            A   = trDsW2/(p*eta^2) - 1 + 2*gam_W - 2*gam/p;
            den = den1 + c*(trDsW2/(p*eta^2) + gam_W - 2*gam/p) + kappa*A;
        else
            A   = trDsW2/(p*eta^2) - 1 + gam_W - 2*gam/p;
            den = den1 + c*(trDsW2/(p*eta^2) - 2*gam/p) + kappa*A;
        end

        if den <= 1e-12
            beta = 1;
        else
            beta = num/den;
        end
        beta = min(1,max(0,beta));

        risk_k = beta * (1 - gam_V);

        if risk_k < risk_best
            risk_best = risk_k;
            beta_best = beta;
            idx_best  = kk;
        end
    end

    Wbest = W_list{idx_best};
    Sigma_out = beta_best*(Wbest .* Sigma_base) + (1-beta_best)*eta_base*eye(p);
    %Sigma_out = (Sigma_out + Sigma_out')/2;
    %Sigma_out = Sigma_out + 1e-10*eta_base*eye(p);
end




% function Sigma = huber_cov(X, c, tol, max_it)
% [m, N] = size(X);
% Sigma = eye(m);
% for it = 1:max_it
%     Sigma_prev = Sigma;
%     Minv = inv(Sigma);
%     acc  = zeros(m);
%     for k = 1:N
%         xk = X(:,k);
%         d2 = real(xk'*(Minv*xk));
%         r  = sqrt(max(d2, 1e-10));
%         if r <= c, w = 1; else, w = c/r; end
%         acc = acc + w*(xk*xk');
%     end
%     Sigma = (acc/N);
%     Sigma = Sigma * (m / max(real(trace(Sigma)),1e-12));
%     if norm(Sigma - Sigma_prev,'fro') / max(norm(Sigma_prev,'fro'),1e-10) < tol
%         break;
%     end
% end
% end
% 
% function Sigma = student_cov(X, nu, tol, max_it)
% [m, N] = size(X);
% Sigma = eye(m);
% for it = 1:max_it
%     Sigma_prev = Sigma;
%     Minv = inv(Sigma);
%     acc  = zeros(m);
%     for k = 1:N
%         xk = X(:,k);
%         d2 = real(xk'*(Minv*xk));
%         w  = (nu + m) / (nu + max(d2, 1e-10));
%         acc = acc + w*(xk*xk');
%     end
%     Sigma = (acc/N);
%     Sigma = Sigma * (m / max(real(trace(Sigma)),1e-12));
%     if norm(Sigma - Sigma_prev,'fro') / max(norm(Sigma_prev,'fro'),1e-10) < tol
%         break;
%     end
% end
% end
% 
% function Sigma = tdist2_shrink_cov(X, nu, tol, max_it)
% [m, N] = size(X);
% 
% S = zeros(m);
% for k = 1:N
%     xk  = X(:,k);
%     nk2 = real(xk'*xk);
%     S   = S + (xk*xk')/max(nk2,1e-12);
% end
% S = S/N;
% 
% trS2 = real(trace(S*S));
% zeta_hat = (m*trS2 - m)/max(N-1,1e-12);
% zeta_hat = max(zeta_hat, 0);
% 
% p = m; n = N;
% a = (nu + p) / (nu + p + 2);
% 
% den = ((n - 1 + 2*a)*zeta_hat) + (a*(p + 2) - 1);
% if den <= 0
%     rho = 0;
% else
%     rho = (n*zeta_hat)/den;
%     rho = max(0, min(1, rho));
% end
% alpha = 1 - rho;
% 
% Sigma = eye(m);
% for it = 1:max_it
%     Sigma_prev = Sigma;
%     Minv = inv(Sigma);
% 
%     acc = zeros(m);
%     for k = 1:N
%         xk = X(:,k);
%         d2 = real(xk'*(Minv*xk));
%         w  = (nu + m)/(nu + max(d2,1e-12));
%         acc = acc + w*(xk*xk');
%     end
% 
%     Sigma = rho*(acc/N) + alpha*eye(m);
%     Sigma = Sigma * (m / max(real(trace(Sigma)),1e-12));
% 
%     if norm(Sigma - Sigma_prev,'fro') / max(norm(Sigma_prev,'fro'),1e-12) < tol
%         break;
%     end
% end
% end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


function kappahat = elliptical_kurtosis(X,print_info)
% ELLIPTICAL_KURTOSIS computes the estimate of the elliptical kurtosis 
% parameter of a p-dimensional distribution given the data set X. 
% Function assumes that the data X is already centered (by sample mean when  
% mean vector is not known or by the true mean vector when it is known).  
%
% kappahat = elliptical_kurttos(X,...)
%
% INPUT:
%   X               data matrix of size n x p (rows are observations)
% Optional inputs:
%   print_info      (logical) verbose flag. Default=false
%
% Adapted from toolbox: RegularizedSCM ({esa.ollila,elias.raninen}@aalto.fi)
%--------------------------------------------------------------------------

[n,p] = size(X);

if isreal(X) 
    ka_lb = -2/(p+2); % theoretical lower bound for the kurtosis parameter
else 
    ka_lb = -1/(p+1); % theoretical lower bound for kurtosis parameter
end

if nargin < 2 || isempty(print_info)
    print_info = false;
end

vari =  mean(abs(X).^2);

indx = (vari==0);
if any(indx)
    if print_info
        fprintf('elliptical_kurtosis : found a variable with a zero sample variance\n');
        fprintf('         ...ignoring the variable in the calculation\n');
    end
end

if isreal(X) 
    kurt1n = (n-1)/((n-2)*(n-3));
    g2 = mean(X(:,~indx).^4)./(vari(~indx).^2)-3;
    G2 = kurt1n*((n+1)*g2 + 6);
    kurtest = mean(G2);
    kappahat = (1/3)*kurtest;
else
    g2 = mean(abs(X(:,~indx)).^4)./(vari(~indx).^2)-2;
    kurtest = mean(g2);
    kappahat = (1/2)*kurtest;
end

if kappahat > 1e6
    error('ellkurt: something is worong, too large value for kurtosis\n');
end

if kappahat <= ka_lb + (abs(ka_lb))/40
      kappahat = ka_lb + (abs(ka_lb))/40;
end
end

%% FUNCTION sphericity_ell2
function gam_V = sphericity_ell2(tr2a,tr2b,trS,n,p,kappa,mu_known,isrealX)
% SPHERICITY_ELL2 estimator of V o Sigma based on an estimator  V o S
% where S is the sample covariance matrix and V is the symmetric template 
% matrix whose diagonals are equal to 1. 
%
% INPUTS:
%   tr2_a = || V o S ||^2 
%   tr2_b = d_S'*(V o V)*d_S
%   trS = trace(S)
%   kappa = elliptical kurtosis estimate 
%   n = number of samples 
%   p = dimension 

if mu_known 
    a = (1 + kappa)/(n+kappa);
    b = (n*(kappa+n))/((n-1)*(n+2+3*kappa));
else
    a =  (1/(n+kappa))*( n/(n-1) + kappa); 
    if isrealX 
        b =  ((kappa  + n)*(n-1)^2)/((n-2)*(3*kappa*(n-1) + n*(n+1)));
    else
        b = ( n*(n-1)^2*(kappa + n))/(2*kappa*n*(n^2 - 4*n + 3) - kappa^2*(n-1)^2 + n^2 *( n^2 - 2*n  - 1));
    end
end 
trS_sq = trS^2;
gam_V = p * b * ( tr2a/trS_sq - a * (tr2b/trS_sq) ); 
gam_V = min (p , max(1,gam_V));

end



%%
function gam_V = sphericity_ell1(tr2a,tr2b,n,p,d,isrealX)
% INPUTS:
%   tr2a = || V o SSCM ||^2 
%   tr2b = d_SSCM'*(V o V)*d_SSCM, d_SSCM = diag(SSCM)
%   n = number of samples 
%   p = dimension 
%   d = n x 1 vector with ith component given by || X(i,:) ||
%
% If d is given, then the sphericity estimator uses a 
% correction factor developed in C. Zou et. al.
% "Multivariate sign-based high-dimensional tests for
% sphericity," Biometrika, vol. 101, no. 1, pp. 229–236,
% 2014, that improves the sphericity estimator when p/n is large.
% 

if nargin < 6 || isempty(isrealX)
    isrealX = true;
end

if ~isempty(d) %&& isrealX
    m3 = mean(d.^(-3));
    m2 = mean(d.^(-2));
    m1 = mean(1./d);
    ratio = m2/(m1^2);
    ratio3 = m3/(m1^3);
    delta = (1/n^2)*(2 - 2*ratio + ratio^2) + ...
       (1/n^3)*(8*ratio - 6*ratio^2 + 2*ratio*ratio3 - 2*ratio3);
else
    delta = 0;
end

gam_V = p*(n/(n-1))*( tr2a - (1/n) * tr2b );
gam_V  = gam_V - p*delta;
gam_V = min (p , max(1,gam_V));
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [Csgn,muhat,d] = SpatialSCM(X,mu_known,muhat)
% SPATIALSCM computes the spatial sign covariance matrix.
%
% INPUTS:
%
%   X               data matrix of size n x p (rows are observations)
%                   can be complex-valued or real-valued data.
% OPTIONAL INPUTS:
%
%   is_centered     (logical) is the X already centered. Default=false.
%   muhat           1 x p vector (e.g., spatial median of the data) to be
%                   used for centering the data.
%
% OUTPUTS:
%
%   Csgn            Spatial sign covariance matrix (p x p matrix)
%   muhat           Spatial median (1 x p vector) or the given muhat vector
%   d               Euclidean lengths of (centered) observations.
%
% By E. Ollila and E. Raninen (2020)

print_info = false;
p = size(X,2);

if nargin < 2 || isempty(mu_known)
    mu_known = false;
end

if ~mu_known
    if print_info
        fprintf('centering the data');
    end
    if nargin < 3
        muhat = spatmed(X);
    else
        assert(isequal(size(muhat),[1 p]));
    end
    X = bsxfun(@minus,X,muhat);
else
  muhat = [];
  if print_info
      fprintf('Not centering the data');
  end
end

d = sqrt(sum(X.*conj(X),2));
X = X(d~=0,:); % eliminate observations that have zero length
n = size(X,1);
X = bsxfun(@rdivide, X,d(d~=0));
Csgn = X'*X/n; % Sign covariance matrix
d(d<1.0e-10)= 1.0e-10;
end



%%
function  smed = spatmed(X,print_info)
% SPATMED computes the spatial median of the data set X.
%
% INPUTS:
%   X               data matrix of size n x p (rows are observations)
%                   Can be complex- or real-valued. 
% OPTIONAL INPUTS:
%   print_info      (logical) verbose flag. Default=false
%
% modified from toolbox:
% RegularizedSCM available from http://users.spa.aalto.fi/esollila/regscm/
%
% By E. Ollila and E. Raninen (2020)

if nargin ==1
    print_info = false;
end

if ~islogical(print_info)
    error('Input ''print_info'' needs to be logical');
end

len = sum(X.*conj(X),2); 
X = X(len~=0,:);
n = size(X,1);

if isreal(X)
    smed0 = median(X);
else
    smed0 = mean(X);
end
norm0 = norm(smed0);

iterMAX = 500;
EPS = 1.0e-4;
%TOL = 1.0e-6;
TOL = 1.0e-10;

for iter = 1:iterMAX

   Xc = bsxfun(@minus,X,smed0);
   len = sqrt(sum(Xc.*conj(Xc),2)); 
   len(len<EPS)= EPS;
   Xpsi = bsxfun(@rdivide, Xc, len);
   update = sum(Xpsi)/sum(1./len);
   smed = smed0 + update;

   dis = norm(update)/norm0;
   %fprintf('At iter = %3d, dis=%.6f\n',iter,dis);

   if (dis<=TOL)
       break;
   end
   smed0 = smed;
   norm0 = norm(smed);

end

if print_info
   fprintf('spatmed::convergence at iter = %3d, dis=%.10f\n',iter,dis);
end
end

%%