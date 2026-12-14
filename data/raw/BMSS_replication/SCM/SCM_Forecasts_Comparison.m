clear all; %close all
addpath('../tools')
addpath('../tools/Simstools')

load benchres_feb2019
OECD = xlsread('../data/June2016Forecasts.xlsx','data','D6:D106','basic'); % OECD EO June 2016 forecasts
BoE  = xlsread('../data/June2016Forecasts.xlsx','data','E6:E106','basic'); % BoE May 2016 forecasts
OECD = log([OECD;NaN(9,1)]/mean(OECD(1:4)));
BoE  = log([BoE;NaN(3,1)]/mean(BoE(1:4)));

plot_start = 2015;
forecastdates = [2019, 2019.75];
plot_offset = Y1(timeline==2016.25,1);

figure
kkk = jbfill(timeline(timeline>=plot_start & timeline<forecastdates(1),1)', ...
    100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) + errstd(1) - plot_offset)',...
    100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) - errstd(1) - plot_offset)',[0.8,0.8,0.8],[0.8,0.8,0.8],1,1);  
hold on
ha = plot(timeline(timeline>=plot_start & timeline<forecastdates(1),1), 100*(Y1(timeline>=plot_start & timeline<forecastdates(1),1) - plot_offset),'k-', ...
    timeline(timeline>=plot_start & timeline<forecastdates(1), 1), 100*(Y0_plot(timeline>=plot_start & timeline<forecastdates(1),1) - plot_offset),'r-', ...
    timeline(timeline>=plot_start & timeline<forecastdates(1),1), 100*(OECD(timeline>=plot_start & timeline<forecastdates(1),1) - OECD(timeline==2016.25)),'b--', ...
    timeline(timeline>=plot_start & timeline<forecastdates(1), 1), 100*(BoE(timeline>=plot_start & timeline<forecastdates(1),1) - BoE(timeline==2016.25)),'g--','LineWidth',1.5);

legend(ha, 'UK', 'Doppelganger','OECD forecast: June 2016', 'BoE forecast: May 2016','Location', 'northwest')

vline(2016.25,'k:','Brexit Vote')
%xlabel('quarter');
ylabel('deviation from 2016Q2 (percent)');
xticks([2015 2016 2017 2018 2019])
xticklabels({'2015Q1','2016Q1','2017Q1','2018Q1','2019Q1'})
xlim([plot_start, 2019])
set(gca,'Layer','top')