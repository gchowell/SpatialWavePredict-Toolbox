function [cumulative1,outbreakx,caddate1,cadregion,caddisease,datatype,DT, ...
    datevecfirst1,datevecend1,numstartpoints,topmodelsx,B,flag1,typedecline2]=options()
% U.S. sensitivity analysis. Same data, fitting and noise settings as the
% shipped example, with six potential components. Forecast 30 days.
global method1 npatches_fixed onset_fixed dist1 smoothfactor1 calibrationperiod1
cumulative1=1;
outbreakx=52;
caddate1='05-11-2020';
cadregion='USA';
caddisease='coronavirus';
datatype='cases';
DT=1;
datevecfirst1=[2020 2 27];
datevecend1=[2021 5 31];
numstartpoints=20;
topmodelsx=4;
B=300;
flag1=1;
typedecline2=[1 2];
method1=0;
dist1=2;
npatches_fixed=6;
onset_fixed=0;
smoothfactor1=7;
calibrationperiod1=90;
end
