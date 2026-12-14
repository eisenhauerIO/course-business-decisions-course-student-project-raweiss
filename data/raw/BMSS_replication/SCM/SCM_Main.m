clear; close all
addpath('../tools')
addpath('../tools/Simstools')
rng(1)

start_date = 1995;
treatment_date = 2016.25;
% start_date_covariates = 1995;
start_date_covariates = 2015.25;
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
                '_raw(timeline >= start_date_covariates & timeline <= treatment_date, :, :) ./ real_gdp_raw(timeline >= start_date_covariates & timeline <= treatment_date, :), 1);']);
        elseif ii==5
            eval(['data_cov_long(:, :, ii) = 100 .* [NaN(1, size(data_cov_long, 2)); diff(log(', covariate_names{ii}, data_transformation, '))];']);
            eval(['mean_',covariate_names{ii},'= 100 .* nanmean(diff(log(',covariate_names{ii},'_raw(timeline >= start_date_covariates & timeline <= treatment_date, :, :))),1);']);
        else
            eval(['data_cov_long(:, :, ii) = ', covariate_names{ii}, ';']);
            eval(['mean_',covariate_names{ii},'= nanmean(',covariate_names{ii},'_raw(timeline >= start_date_covariates & timeline <= treatment_date, :, :),1);']);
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
% options = optimset('MaxFunEvals', 100000, 'Display', 'iter', 'MaxIter', 100000, 'TolFun', 1e-11, 'TolX', 1e-3);
options = optimset('MaxFunEvals', 100000, 'Display', 'iter', 'MaxIter', 100000, 'TolFun', 1e-11, 'TolX', 1e-3);

% Get Starting Values 
s = std([X1 X0],[],2);
s1 = s(1);
s2 = s(2:end);
v20 =((s1./s2).^2);
        
switch optim_choice
    case 1
        v20 = log(v20); %transform to unconstrained domain
        [v2,fminv,exitflag] = fminsearch('loss_function_transformed',v20,options,X1,X0,Z1,Z0);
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
        [v22,fminv,exitflag] = fminsearch('loss_function_transformed',v2,options,X1,X0,Z1,Z0);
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
w = abs(w);

%% plot preparations

% data including post-vote sample
if covariate_dum
    Y0 = cat(3, data_treat_long(:, index_co), data_cov_long(:, index_co, :));
    Y1 = squeeze(cat(3, data_treat_long(:, index_tr), data_cov_long(:, index_tr, :)));
    
    if mean_dum
        Y0_means = mean_cov(:, index_co);
        Y1_means = mean_cov(:, index_tr);
        Y0_means_comb = Y0_means * w;
        
        T = table(Y1_means, Y0_means_comb,'VariableNames',{'UK','Doppelganger'}, 'RowNames',covariate_names)
    end

else
    Y0 = data_treat_long(:, index_co);
    Y1 = data_treat_long(:, index_tr);
end
Y0_comb = NaN(size(Y0, 1), n_cov + 1);
for ii = 1:n_cov + 1
    Y0_comb(:, ii) = Y0(:, :, ii) * w;
end
diff_mat = Y1 - Y0_comb;
errstd   = std(diff_mat(1:treatment_entry - 1, :), 1);

% save output for VARs and robustness
Y0_plot = Y0_comb(:,1);
% save benchres_feb2019 Y0_plot Y1 diff_mat errstd timeline forecastdates w treatment_entry

%% zoomed-in plot

plot_start = 2015;

figure

plot_offset = Y1(timeline==2016.25,1);

kkk = jbfill(timeline(timeline>=plot_start & timeline<forecastdates(1),1)', 100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) + errstd(1) - plot_offset)',...
    100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) - errstd(1) - plot_offset)',[0.8,0.8,0.8],[0.8,0.8,0.8],1,1);  
hold on
ha = plot(timeline(timeline>=plot_start & timeline<forecastdates(1),1), 100*(Y1(timeline>=plot_start & timeline<forecastdates(1),1) - plot_offset),'b-', ...
    timeline(timeline>=plot_start & timeline<forecastdates(1), 1), 100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) - plot_offset),'r-','LineWidth',1.5);
%legend(ha, 'UK', 'Doppelganger', 'Location', 'northwest');

vline(2016.25,'k:','Brexit Vote')
%xlabel('quarter');
ylabel('deviation from 2016Q2 (percent)');
xticks([2015 2016 2017 2018 2019])
xticklabels({'2015Q1', '2016Q1','2017Q1','2018Q1','2019Q1'})
xlim([plot_start, 2019])
set(gca,'Layer','top')

if print_fig
    print(['figures/',print_name, data_transformation,'_',num2str(floor(start_date)),'_plotstart_',num2str(plot_start),'_eo_nov2018_shortcov.eps'],'-depsc2')
%     print(['figures/brexit_',print_name,'_',num2str(floor(start_date)),'_plotstart_',num2str(plot_start),'_final.png'],'-dpng')
end

%% wide-angle plot

plot_start = 1995;

figure

kkk = jbfill(timeline(timeline>=plot_start & timeline<forecastdates(1),1)', 100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) + errstd(1))',...
    100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) - errstd(1))',[0.8,0.8,0.8],[0.8,0.8,0.8],1,1);  
hold on
ha = plot(timeline(timeline>=plot_start & timeline<forecastdates(1),1), 100*(Y1(timeline>=plot_start & timeline<forecastdates(1),1)),'b-', ...
    timeline(timeline>=plot_start & timeline<forecastdates(1), 1), 100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1)),'r-','LineWidth',1.5);
legend(ha, 'UK', 'Doppelganger', 'Location', 'northwest');

vline(2016.25,'k:','Brexit Vote')
%xlabel('quarter');
ylabel('deviation from 1995 (percent)');
xticks([1995 1998 2001 2004 2007 2010 2013 2016 2019])
xticklabels({'1995Q1', '1998Q1', '2001Q1', '2004Q1', '2007Q1', '2010Q1', '2013Q1', '2016Q1', '2019Q1'})
xlim([plot_start, 2019])
set(gca,'Layer','top')

if print_fig
    print(['figures/',print_name, data_transformation,'_',num2str(floor(start_date)),'_plotstart_',num2str(plot_start),'_eo_nov2018_shortcov.eps'],'-depsc2')
%     print(['figures/brexit_',print_name,'_',num2str(floor(start_date)),'_plotstart_',num2str(plot_start),'_final.png'],'-dpng')
end

%% Tables

weights = w;
weights(abs(w)<10^-4)=0;
T = table(weights,'RowNames',country_names(index_co))
