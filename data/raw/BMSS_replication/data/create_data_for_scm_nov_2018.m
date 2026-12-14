clear

timeline = (1960:0.25:2020.75)';

%% Country names

[~, country_names]=xlsread('data_eo_nov_2018.xlsx','real_gdp','C5:AL5','basic');
n_countries = size(country_names,2);

%% GDP (quarterly)

real_gdp_raw  = xlsread('data_eo_nov_2018.xlsx','real_gdp','C8:AL251','basic');
real_con_raw  = xlsread('data_eo_nov_2018.xlsx','real_priv_cons','C8:AL251','basic');
real_inv_raw  = xlsread('data_eo_nov_2018.xlsx','real_gfcf','C8:AL251','basic');
real_exp_raw  = xlsread('data_eo_nov_2018.xlsx','real_exports','C8:AL251','basic');
real_imp_raw  = xlsread('data_eo_nov_2018.xlsx','real_imports','C8:AL251','basic');
real_gov_raw  = xlsread('data_eo_nov_2018.xlsx','real_gov_cons','C8:AL251','basic');
tot_emp_raw   = xlsread('data_eo_nov_2018.xlsx','total_emp_survey','C8:AL251','basic');
lab_prod_raw  = real_gdp_raw ./ tot_emp_raw;
unemp_rate_raw = 0.01 * xlsread('data_eo_nov_2018.xlsx','unemp_rate','C8:AL251','basic');
infl_rate_raw_temp = xlsread('data_eo_nov_2018.xlsx','gdp_deflator','C8:AL251','basic');
infl_rate_raw = 4 .* [NaN(1, size(infl_rate_raw_temp, 2)); diff(log(infl_rate_raw_temp), 1)];

real_gdp = real_gdp_raw ./ nanmean(real_gdp_raw(floor(timeline)==1995,:));
real_con = real_con_raw ./ nanmean(real_con_raw(floor(timeline)==1995,:));
real_inv = real_inv_raw ./ nanmean(real_inv_raw(floor(timeline)==1995,:));
real_exp = real_exp_raw ./ nanmean(real_exp_raw(floor(timeline)==1995,:));
real_imp = real_imp_raw ./ nanmean(real_imp_raw(floor(timeline)==1995,:));
real_gov = real_gov_raw ./ nanmean(real_gov_raw(floor(timeline)==1995,:));
tot_emp  = tot_emp_raw  ./ nanmean(tot_emp_raw(floor(timeline)==1995,:));
lab_prod = lab_prod_raw ./ nanmean(lab_prod_raw(floor(timeline)==1995,:));
unemp_rate  = unemp_rate_raw  ./ nanmean(unemp_rate_raw(floor(timeline)==1995,:));
infl_rate = infl_rate_raw ./ nanmean(infl_rate_raw(floor(timeline)==1995,:));

real_gdp_2016 = real_gdp_raw ./ nanmean(real_gdp_raw(timeline==2016 | timeline==2016.25,:));
real_con_2016 = real_con_raw ./ nanmean(real_con_raw(timeline==2016 | timeline==2016.25,:));
real_inv_2016 = real_inv_raw ./ nanmean(real_inv_raw(timeline==2016 | timeline==2016.25,:));
real_exp_2016 = real_exp_raw ./ nanmean(real_exp_raw(timeline==2016 | timeline==2016.25,:));
real_imp_2016 = real_imp_raw ./ nanmean(real_imp_raw(timeline==2016 | timeline==2016.25,:));
real_gov_2016 = real_gov_raw ./ nanmean(real_gov_raw(timeline==2016 | timeline==2016.25,:));
tot_emp_2016  = tot_emp_raw  ./ nanmean(tot_emp_raw(timeline==2016  | timeline==2016.25,:));
lab_prod_2016 = lab_prod_raw ./ nanmean(lab_prod_raw(timeline==2016 | timeline==2016.25,:));
unemp_rate_2016 = unemp_rate_raw ./ nanmean(unemp_rate_raw(timeline==2016 | timeline==2016.25,:));
infl_rate_2016 = infl_rate_raw ./ nanmean(infl_rate_raw(timeline==2016 | timeline==2016.25,:));

%% Population data (annual)
pop_annual  = xlsread('data_eo_nov_2018.xlsx','pop_15p_a','C8:AL68','basic');
timeline_annual = (1960.75:2020.75)';
pop_quarterly = interp1(timeline_annual, pop_annual, timeline);

real_gdp_pc_raw = real_gdp_raw ./ pop_quarterly;
real_con_pc_raw = real_con_raw ./ pop_quarterly;
real_inv_pc_raw = real_inv_raw ./ pop_quarterly;
real_exp_pc_raw = real_exp_raw ./ pop_quarterly;
real_imp_pc_raw = real_imp_raw ./ pop_quarterly;
real_gov_pc_raw = real_gov_raw ./ pop_quarterly;
tot_emp_pc_raw  = tot_emp_raw ./ pop_quarterly;
lab_prod_pc_raw = lab_prod_raw;
unemp_rate_pc_raw = unemp_rate_raw;
infl_rate_pc_raw = infl_rate_raw;

real_gdp_pc = real_gdp_pc_raw ./ nanmean(real_gdp_pc_raw(floor(timeline)==1995,:));
real_con_pc = real_con_pc_raw ./ nanmean(real_con_pc_raw(floor(timeline)==1995,:));
real_inv_pc = real_inv_pc_raw ./ nanmean(real_inv_pc_raw(floor(timeline)==1995,:));
real_exp_pc = real_exp_pc_raw ./ nanmean(real_exp_pc_raw(floor(timeline)==1995,:));
real_imp_pc = real_imp_pc_raw ./ nanmean(real_imp_pc_raw(floor(timeline)==1995,:));
real_gov_pc = real_gov_pc_raw ./ nanmean(real_gov_pc_raw(floor(timeline)==1995,:));
tot_emp_pc  = tot_emp_pc_raw;
lab_prod_pc = lab_prod_pc_raw;
unemp_rate_pc = unemp_rate_pc_raw;
infl_rate_pc = infl_rate_pc_raw;

%% Save variables

variable_names = {'pop', ...
    'real_gdp', 'real_gdp_2016', 'real_gdp_raw', 'real_gdp_pc', 'real_gdp_pc_raw', ...
    'real_con', 'real_con_2016', 'real_con_raw', 'real_con_pc', 'real_con_pc_raw', ...
    'real_inv', 'real_inv_2016', 'real_inv_raw', 'real_inv_pc', 'real_inv_pc_raw', ...
    'real_exp', 'real_exp_2016', 'real_exp_raw', 'real_exp_pc', 'real_exp_pc_raw', ...
    'real_imp', 'real_imp_2016', 'real_imp_raw', 'real_imp_pc', 'real_imp_pc_raw', ...
    'real_gov', 'real_gov_2016', 'real_gov_raw', 'real_gov_pc', 'real_gov_pc_raw', ...
    'tot_emp',  'tot_emp_2016',  'tot_emp_raw',  'tot_emp_pc',  'tot_emp_pc_raw', ...
    'lab_prod', 'lab_prod_2016', 'lab_prod_raw', 'lab_prod_pc', 'lab_prod_pc_raw',...
    'unemp_rate', 'unemp_rate_2016', 'unemp_rate_raw', 'unemp_rate_pc', 'unemp_rate_pc_raw', ...
    'infl_rate', 'infl_rate_2016', 'infl_rate_raw', 'infl_rate_pc', 'infl_rate_pc_raw'...
    };

save brexit_data_raw_eo_nov2018 timeline country_names variable_names pop_quarterly ...
    real_gdp real_gdp_2016 real_gdp_raw real_gdp_pc real_gdp_pc_raw ...
    real_con real_con_2016 real_con_raw real_con_pc real_con_pc_raw ... 
    real_inv real_inv_2016 real_inv_raw real_inv_pc real_inv_pc_raw ...
    real_exp real_exp_2016 real_exp_raw real_exp_pc real_exp_pc_raw ...
    real_imp real_imp_2016 real_imp_raw real_imp_pc real_imp_pc_raw ...
    real_gov real_gov_2016 real_gov_raw real_gov_pc real_gov_pc_raw ...
    tot_emp  tot_emp_2016  tot_emp_raw  tot_emp_pc  tot_emp_pc_raw  ...
    lab_prod lab_prod_2016 lab_prod_raw lab_prod_pc lab_prod_pc_raw ...
    unemp_rate  unemp_rate_2016  unemp_rate_raw  unemp_rate_pc  unemp_rate_pc_raw  ...
    infl_rate infl_rate_2016 infl_rate_raw infl_rate_pc infl_rate_pc_raw

