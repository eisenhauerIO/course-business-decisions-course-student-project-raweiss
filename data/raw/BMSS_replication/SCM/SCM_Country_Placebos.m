clear; close all
addpath('../tools')
addpath('../tools/Simstools')
addpath('../tools/latexTable')
rng(2)

start_date = 1995;
treatment_date = 2016.25;

full_sample = 0;        % full_sample = 1 for country placebos in all donor countries, full_sample=0 for country placebos 
                        % only in donor countries with positive weight in baseline UK doppelganger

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

data_info.n_predict = 0;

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

% deal with missing values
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

data_info.timeline = timeline;
data_info.timeline(timeline<start_date) = [];
data_info.n_outcome = size(data_treat_long,1) - data_info.n_predict;
missing_treatment = find(any(isnan(data_treat_long(data_info.n_predict+1:end,:)),1));
data_info.treatment_date = treatment_date;

data_info.country_names = country_names; % needed later
data_info.n_countries = size(data_info.country_names, 2);

%% Optimization

if full_sample == 1

diff_mat = NaN(data_info.n_outcome, data_info.n_countries);
parfor jj = 1:data_info.n_countries
    [w, Y1, Y1_synth] = find_synthetic_control_revised(data_info.country_names(jj), data_treat, data_info, optim_choice, ...
        covariate_dum,mean_dum,mean_cov,outer_loop,data_treat_long,data_cov_long,n_cov);
    diff_mat(:, jj) = Y1(:,1) - Y1_synth;
end

%% Plot results

T0 = find(data_info.timeline == data_info.treatment_date);
RMSPEpre    = sqrt(mean(diff_mat(1:T0-1, :).^2));
RMSPEpost   = sqrt(mean((diff_mat(T0+1:end, :) - diff_mat(T0, :)).^2));
relative_RMSPE = RMSPEpost ./ RMSPEpre;
[relative_RMSPE_sorted, RMSPE_ind] = sort(relative_RMSPE);

figure
scatter(relative_RMSPE_sorted, 1:data_info.n_countries),
% title('Ratio of Post- to Pre-Brexit RMSPE')
xlabel('Postperiod RMSPE / Preperiod RMSPE')
set(gca, 'YTick', 1:1:data_info.n_countries, 'YTickLabel', data_info.country_names(RMSPE_ind))
axis tight

% print('figures/brexit_country_placebo_rmspe.eps','-depsc2')

MAPEpre    = max(abs(diff_mat(1:T0-1, :)));
MAPEpost   = max(abs(diff_mat(T0+1:end, :) - diff_mat(T0, :)));
relative_MAPE = MAPEpost ./ MAPEpre;
[relative_MAPE_sorted, MAPE_ind] = sort(relative_MAPE);

figure
scatter(relative_MAPE_sorted, 1:data_info.n_countries),
% title('Ratio of Post- to Pre-Brexit MAPE')
xlabel('Postperiod MAPE / Preperiod MAPE')
set(gca, 'YTick', 1:1:data_info.n_countries, 'YTickLabel', data_info.country_names(MAPE_ind))
axis tight
% print('figures/brexit_country_placebo_mape.eps','-depsc2')

index_tr  = find(strcmp(data_info.country_names(1,:),'United Kingdom'));
plot_start = 2015;
diff_mean = mean(diff_mat(floor(timeline)==2015,:));
diff_mat_plot = diff_mat - repmat(diff_mean,length(diff_mat),1);
std_c = std(diff_mat_plot(timeline<=2016,:));

figure
hap = plot(timeline(timeline>=plot_start & timeline<forecastdates(1)),diff_mat_plot(timeline>=plot_start & timeline<forecastdates(1),:)./std_c, ...
    'color',[0.8,0.8,0.8],'LineWidth',1);
hold on
ha = plot(timeline(timeline>=plot_start & timeline<forecastdates(1)),diff_mat_plot(timeline>=plot_start & timeline<forecastdates(1),index_tr)./std_c(index_tr),'k','LineWidth',2.5);
ylabel('standardized Doppelganger gaps')
legend([ha,hap(1)],'UK','Donor pool countries','Location','Southwest')
vline(2016.25,'k:','Brexit Vote')
xticks([2015 2016 2017 2018 2019])
xticklabels({'2015Q1', '2016Q1', '2017Q1', '2018Q1' '2019Q1'})
xlim([2015,2019])
box off

else
donor_pool = {'Germany','Hungary','Iceland','Ireland','Italy','New Zealand','United States','United Kingdom'};
diff_mat = NaN(data_info.n_outcome,length(donor_pool));
for jj = 1:length(donor_pool)
    [w, Y1, Y1_synth] = find_synthetic_control_revised(donor_pool(jj), data_treat, data_info, optim_choice,covariate_dum, ...
        mean_dum,mean_cov,outer_loop,data_treat_long,data_cov_long,n_cov);
    diff_mat(:, jj) = Y1(:,1) - Y1_synth;
end

if full_sample == 0
    save res_country_placebo_select timeline diff_mat forecastdates w treatment_entry 
else
    save res_country_placebo_all timeline diff_mat forecastdates w treatment_entry 
end

%% Plot results

T0 = find(data_info.timeline == data_info.treatment_date);
RMSPEpre    = sqrt(mean(diff_mat(1:T0-1, :).^2));
RMSPEpost   = sqrt(mean((diff_mat(T0+1:end, :) - diff_mat(T0, :)).^2));
relative_RMSPE = RMSPEpost ./ RMSPEpre;
[relative_RMSPE_sorted, RMSPE_ind] = sort(relative_RMSPE);

figure
scatter(relative_RMSPE_sorted, 1:length(donor_pool)),
% title('Ratio of Post- to Pre-Brexit RMSPE')
xlabel('Postperiod RMSPE / Preperiod RMSPE')
set(gca, 'YTick', 1:1:length(relative_RMSPE_sorted), 'YTickLabel', donor_pool(RMSPE_ind))
axis tight

% print('figures/brexit_country_placebo_rmspe.eps','-depsc2')

MAPEpre    = max(abs(diff_mat(1:T0-1, :)));
MAPEpost   = max(abs(diff_mat(T0+1:end, :) - diff_mat(T0, :)));
relative_MAPE = MAPEpost ./ MAPEpre;
[relative_MAPE_sorted, MAPE_ind] = sort(relative_MAPE);

figure
scatter(relative_MAPE_sorted, 1:length(donor_pool)),
% title('Ratio of Post- to Pre-Brexit MAPE')
xlabel('Postperiod MAPE / Preperiod MAPE')
set(gca, 'YTick', 1:1:length(donor_pool), 'YTickLabel', donor_pool(MAPE_ind))
axis tight
% print('figures/brexit_country_placebo_mape.eps','-depsc2')

index_tr  = find(strcmp(donor_pool(1,:),'United Kingdom'));
plot_start = 2015;
diff_mean = mean(diff_mat(floor(timeline)==2015,:));
diff_mat_plot = diff_mat - repmat(diff_mean,length(diff_mat),1);
std_c = std(diff_mat_plot(timeline<=2016,:));

figure
hap = plot(timeline(timeline>=plot_start & timeline<forecastdates(1)),diff_mat_plot(timeline>=plot_start & timeline<forecastdates(1),:)./std_c, ...
    'color',[0.8,0.8,0.8],'LineWidth',1);
hold on
ha = plot(timeline(timeline>=plot_start & timeline<forecastdates(1)),diff_mat_plot(timeline>=plot_start & timeline<forecastdates(1),index_tr)./std_c(index_tr),'k','LineWidth',2.5);
ylabel('standardized Doppelganger gaps')
legend([ha,hap(1)],'UK','Donor pool countries','Location','Southwest')
vline(2016.25,'k:','Brexit Vote')
xticks([2015 2016 2017 2018 2019])
xticklabels({'2015Q1', '2016Q1', '2017Q1', '2018Q1' '2019Q1'})
xlim([2015,2019])
box off

end


