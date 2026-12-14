clear; close all
addpath('../tools')
addpath('../tools/Simstools')
rng(1)

start_date = 1995;
treatment_date = 2016.25;

print_fig = 0; % save figure
optim_choice = 4; % 1: fminsearch, 2: csminwel, 3: fmincon, 4: csminwel followed by fminsearch
plot_select = [1; 2; 3; 4; 5];
outer_loop = 0; % 1: only gdp errors in outer loop; 0: all variables included
covariate_dum = 1; % 0: match output only
mean_dum = 1; % match on pre-vote means of covariates (plots paths anyway); only works if covariate_dum == 1
data_transformation = ' '; % ' ' '_raw' '_raw_pc' '_2016'' '_pc' % select one of the transformations. 
% ' ' means normalized to 1995, raw is non-normalized
% tot_emp, unemp_rate, infl_rate, and lab_prod per cap vars are just the non-per cap variables

%% Get Data and stack it for synthetic control method

% dataset created in create_data_for_scm_nov_2018.m
load('../data/brexit_data_raw_eo_nov2018.mat');

log_real_gdp_pc = log(real_gdp_pc);
log_real_gdp_pc_raw = log(real_gdp_pc_raw);

% set treatment variable
eval(['data_treat_long = log(real_gdp', data_transformation, ');']);
data_treat = data_treat_long(timeline >= start_date & timeline <= treatment_date, :, :); % matching includes treatment date quarter
data_treat_long(timeline < start_date, :) = [];
plot_name = {'gdp'};
print_name = 'gdp';
forecastdates = [2019, 2020.75];

% choose covariates to include
if covariate_dum
    % choose from: 'real_con', 'real_inv', 'real_exp', 'real_imp', 'tot_emp', 'lab_prod', 'unemp_rate', 'infl_rate'
    covariate_names = {'real_con', 'real_inv', 'real_exp', 'real_imp', 'lab_prod', 'tot_emp_pc'};
    plot_name = [plot_name, {'private consumption', 'investment', 'exports', 'imports', 'labor productivity', 'total employment share'}];

    n_cov = length(covariate_names);
    data_cov_long = [];
    mean_cov = [];
    for ii = 1:n_cov       
        if ii==1 || ii==2 || ii==3 || ii==4
            eval(['data_cov_long(:, :, ii) = log(', covariate_names{ii}, data_transformation, ');']);
            eval(['mean_',covariate_names{ii},'= nanmean(',covariate_names{ii}, ...
                '_raw(timeline >= start_date & timeline <= treatment_date, :, :) ./ real_gdp_raw(timeline >= start_date & timeline <= treatment_date, :), 1);']);
        elseif ii==5
            eval(['data_cov_long(:, :, ii) = 100 .* [NaN(1, size(data_cov_long, 2)); diff(log(', covariate_names{ii}, data_transformation, '))];']);
            eval(['mean_',covariate_names{ii},'= 100 .* nanmean(diff(log(',covariate_names{ii},'_raw(timeline >= start_date & timeline <= treatment_date, :, :))),1);']);
        else
            eval(['data_cov_long(:, :, ii) = ', covariate_names{ii}, data_transformation, ';']);
            eval(['mean_',covariate_names{ii},'= nanmean(',covariate_names{ii},'_raw(timeline >= start_date & timeline <= treatment_date, :, :),1);']);
        end
        eval(['mean_cov = [mean_cov; mean_', covariate_names{ii},'];']);
    end
    data_cov = data_cov_long(timeline >= start_date & timeline <= treatment_date, :, :);
    data_cov_long(timeline < start_date, :, :) = []; 
else
    n_cov = 0;
    data_cov = [];
end

timeline(timeline < start_date) = [];
treatment_entry = find(timeline == treatment_date);

% deal with missing values
missing_covariates = find(any(any(isnan(data_cov_long),1),3));
missing_treatment = find(any(isnan(data_treat_long), 1));
missing_something = union(missing_covariates, missing_treatment);
data_treat(:, missing_something, :) = [];
data_treat_long(:, missing_something) = [];
if covariate_dum
    mean_cov(:, missing_something) = [];
    data_cov(:, missing_something, :) = [];
    data_cov_long(:, missing_something, :) = [];
end
excluded_countries = country_names(missing_something)
country_names_save = country_names; % needed later
country_names(missing_something) = [];
n_countries = size(country_names, 2);
n_obs_pre = size(data_treat, 1);

%% Built Indices

% Find the entry for the treatment country
index_tr  = find(strcmp(country_names(1,:),'United Kingdom'));
% control countries
index_co = (1:n_countries)';
index_co(index_tr) = [];

%% Define matrices for matching in inner loop using all covariates
if covariate_dum
    if mean_dum
        X0 = [data_treat(:, index_co); mean_cov(:, index_co)];
        X1 = [data_treat(:, index_tr); mean_cov(:, index_tr)];
    else
        % X0 : covariates of control countries
        X0 = data_cov(:, index_co, :);
        
        % X1 : covariates of treatment country
        X1 = data_cov(:, index_tr, :);
        
        % include "lags" of treatment variable
        X0 = cat(3, data_treat(:, index_co), X0);
        X1 = cat(3, data_treat(:, index_tr), X1);
        
        % stack everything in 2d
        splitX0 = num2cell(X0, [1 2]); %split X0 keeping dimension 1 and 2 intact
        X0 = vertcat(splitX0{:}); % stack
        X1 = X1(:);
    end
else
    % include "lags" of treatment variable
    X0 = data_treat(:, index_co);
    X1 = data_treat(:, index_tr);
end

%% Define Matrices for outer loop optimization

% Now pick Z matrices, i.e. the pretreatment period
% over which the loss function should be minimized

if outer_loop
    % output only
    Z0 = data_treat(:, index_co);
    Z1 = data_treat(:, index_tr);
else
    % all observables
    Z0 = X0;
    Z1 = X1;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Optimization
options_gen = optimset('MaxFunEvals', 100000, 'Display', 'iter', 'MaxIter', 100000, 'TolFun', 1e-11, 'TolX', 1e-3);

% Get Starting Values 
s = std([X1 X0],[],2);
s1 = s(1);
s2 = s(2:end);
v20 =((s1./s2).^2);
        
switch optim_choice
    case 1
        v20 = log(v20); %transform to unconstrained domain
        [v2,fminv,exitflag] = fminsearch('loss_function_transformed',v20,options_gen,X1,X0,Z1,Z0);
        % V-weights
        v = [1;exp(v2)]; % retransform
    case 2
        v20 = log(v20); %transform to unconstrained domain
        % set csminwel options
        H0 = 1e-2*eye(length(v20)); %Initial Hessian
        crit = 1e-8; %Tolerance
        nit = 1000;  %Number of iterations
        
        [fminv,v2] = csminwel(@loss_function_transformed,v20,H0,[],crit,nit,X1,X0,Z1,Z0);
        % V-weights
        v = [1;exp(v2)]; % retransform
    case 3
        options = optimset('fmincon');
        [v2,fminv,exitflag] = fmincon('loss_function',v20,[],[],[],[],...
            zeros(size(X1)-1),[],[],options,X1,X0,Z1,Z0);
        % V-weights
        v = [1;v2];
    case 4
        v20 = log(v20); %transform to unconstrained domain
        % set csminwel options
        H0 = 1e-2*eye(length(v20)); %Initial Hessian
        crit = 1e-8; %Tolerance
        nit = 10000;  %Number of iterations
        
        [fminv1,v2] = csminwel(@loss_function_transformed,v20,H0,[],crit,nit,X1,X0,Z1,Z0);
        % V-weights
        % v = [1;exp(v2)]; % retransform
        fprintf('%15.4f',fminv1);
        
        % v20 = log(v); %transform to unconstrained domain
        [v22,fminv,exitflag] = fminsearch('loss_function_transformed',v2,options_gen,X1,X0,Z1,Z0);
        % V-weights
        v = [1;exp(v22)]; % retransform
end
fprintf('%15.4f',fminv);

% Now recover W-weights
D = diag(v);
H = X0'*D*X0;
H = (H+H')/2;
f = - X1'*D*X0;
options = optimoptions('quadprog', 'Display', 'off');
[w,fval,e]=quadprog(H,f,[],[],ones(1,size(X0,2)),1,zeros(size(X0,2),1),ones(size(X0,2),1),[],options);
w0 = abs(w);

%% plot preparations

% data including post-vote sample
if covariate_dum
    Y0 = cat(3, data_treat_long(:, index_co), data_cov_long(:, index_co, :));
    Y1 = squeeze(cat(3, data_treat_long(:, index_tr), data_cov_long(:, index_tr, :)));
    
    if mean_dum
        Y0_means = mean_cov(:, index_co);
        Y1_means = mean_cov(:, index_tr);
        Y0_means_comb = Y0_means * w0;
        
        T = table(Y1_means, Y0_means_comb,'VariableNames',{'UK','Doppelganger'}, 'RowNames',covariate_names)
    end

else
    Y0 = data_treat_long(:, index_co);
    Y1 = data_treat_long(:, index_tr);
end
Y0_comb = NaN(size(Y0, 1), n_cov + 1);
for ii = 1:n_cov + 1
    Y0_comb(:, ii) = Y0(:, :, ii) * w0;
end
diff_mat = Y1 - Y0_comb;
errstd   = std(diff_mat(1:treatment_entry - 1, :), 1);

% save output for VARs and robustness
Y0_plot = Y0_comb(:,1);

% Residuals, covariance matrix and test statistic
n_post_treat = find(timeline==forecastdates(1)-0.25) - treatment_entry;
resid_vec = Y1(timeline<forecastdates(1), 1) - Y0_comb(timeline<forecastdates(1), 1); % error for GDP
cov_mat = eye(n_post_treat, n_post_treat);
andrews_test = resid_vec(treatment_entry+1:end)' / cov_mat * resid_vec(treatment_entry+1:end)

%% Subsampling the distribution

test_container = NaN(treatment_entry-n_post_treat+1, 1);
weight_container = NaN(treatment_entry-n_post_treat+1, n_countries - 1);
for jj = 1:treatment_entry-n_post_treat+1
    
    if covariate_dum
        if mean_dum
            X0 = data_treat(:, index_co); 
            X1 = data_treat(:, index_tr);
            
            X0(jj:jj+ceil(n_post_treat/2)-1,:) = [];
            X1(jj:jj+ceil(n_post_treat/2)-1,:) = [];
            
            X0 = [X0; mean_cov(:, index_co)];
            X1 = [X1; mean_cov(:, index_tr)];
        else
            error('not implemented')
        end
    else
        % include "lags" of treatment variable
        X0 = data_treat(:, index_co);
        X1 = data_treat(:, index_tr);
        
        X0(jj:jj+ceil(n_post_treat/2)-1,:) = [];
        X1(jj:jj+ceil(n_post_treat/2)-1,:) = [];
    end
    
    % Now pick Z matrices, i.e. the pretreatment period
    % over which the loss function should be minimized
    if outer_loop
        % output only
        Z0 = data_treat(:, index_co);
        Z1 = data_treat(:, index_tr);
        
        Z0(jj:jj+ceil(n_post_treat/2)-1,:) = [];
        Z1(jj:jj+ceil(n_post_treat/2)-1,:) = [];
    else
        % all observables
        if mean_dum
            Z0 = data_treat(:, index_co);
            Z1 = data_treat(:, index_tr);
            
            Z0(jj:jj+ceil(n_post_treat/2)-1,:) = [];
            Z1(jj:jj+ceil(n_post_treat/2)-1,:) = [];
            
            Z0 = [Z0; mean_cov(:, index_co)];
            Z1 = [Z1; mean_cov(:, index_tr)];
        else
            error('not implemented')
        end
    end
    
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Now we implement Optimization
    
    % Get Starting Values
    s = std([X1 X0],[],2);
    s1 = s(1);
    s2 = s(2:end);
    v20 =((s1./s2).^2);
    
    switch optim_choice
        case 1
            v20 = log(v20); %transform to unconstrained domain
            [v2,fminv,exitflag] = fminsearch('loss_function_transformed',v20,options_gen,X1,X0,Z1,Z0,w0);
            % V-weights
            v = [1;exp(v2)]; % retransform
        case 2
            v20 = log(v20); %transform to unconstrained domain
            % set csminwel options
            H0 = 1e-2*eye(length(v20)); %Initial Hessian
            crit = 1e-8; %Tolerance
            nit = 1000;  %Number of iterations
            
            [fminv,v2] = csminwel(@loss_function_transformed,v20,H0,[],crit,nit,X1,X0,Z1,Z0,w0);
            % V-weights
            v = [1;exp(v2)]; % retransform
        case 3
            options = optimset('fmincon');
            [v2,fminv,exitflag] = fmincon('loss_function',v20,[],[],[],[],...
                zeros(size(X1)-1),[],[],options,X1,X0,Z1,Z0,w0);
            % V-weights
            v = [1;v2];
        case 4
            v20 = log(v20); %transform to unconstrained domain
            % set csminwel options
            H0 = 1e-2*eye(length(v20)); %Initial Hessian
            crit = 1e-8; %Tolerance
            nit = 1000;  %Number of iterations
            
            [fminv1,v2] = csminwel(@loss_function_transformed,v20,H0,[],crit,nit,X1,X0,Z1,Z0,w0);
            % V-weights
            % v = [1;exp(v2)]; % retransform
            fprintf('%15.4f',fminv1);
            
            % v20 = log(v); %transform to unconstrained domain
            [v22,fminv,exitflag] = fminsearch('loss_function_transformed',v2,options_gen,X1,X0,Z1,Z0,w0);
            % V-weights
            v = [1;exp(v22)]; % retransform
    end
    fprintf('%15.4f',fminv);
    
    % Now recover W-weights
    D = diag(v);
    H = X0'*D*X0;
    H = (H+H')/2;
    f = - X1'*D*X0;
    options = optimoptions('quadprog', 'Display', 'off');
    [w,fval,e]=quadprog(H,f,[],[],ones(1,size(X0,2)),1,zeros(size(X0,2),1),ones(size(X0,2),1),w0,options);
    w = abs(w);
    
    % Residuals, covariance matrix and test statistic
    resid_vec = Y1(:, 1) - (Y0(:, :, 1) * w);
        
    test_container(jj, 1) = resid_vec(jj:jj+n_post_treat-1)' / cov_mat * resid_vec((jj:jj+n_post_treat-1))
    weight_container(jj, :) = w';
end

sum(sort(test_container)<andrews_test)/length(test_container)