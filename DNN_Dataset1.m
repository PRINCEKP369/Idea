clc;
clear;
close all;

f = 2700;
d = 0.245;
c = 1500;
m = 16;
k = 50;

%%% DOA Estimation

LookAngle = (1:180);

DelaySet = (0:m-1)'*d*cosd(LookAngle)/c;

A = exp(-1j*2*pi*f*DelaySet);  %% Steering vector

Nsnap = 3;


Nset = 10000;
Xtrain = zeros(180*Nsnap,Nset);
Ytrain = zeros(180,Nset);
eta = 1;

for i = 1:Nset
    D = randi([1,6],1);
    theta = randi([10,170],[D,1]);
    snr = randi([-5,15],[D,1]);
    snrlin = 10.^(snr/10);
    alpha = sqrt(snrlin);
    
    X = alpha; % Signal from D source  X = [x1(t),x2(t) .....xd(t)].T
    ZnMVDR = [];

    for itr = 1:Nsnap
        

        for ixr= 1:length(theta)
            fact = abs(randn(1));
            theta(ixr) = theta(ixr) + ((itr-1)*fact);
        end
    
        Ad = exp(-1j*2*pi*f*((0:m-1)'*d*cosd(theta')/c)); % Array manifold Ad = [a1 | a2| ... ad]
        
        Xn = Ad.*X';  %%% Received Signal with out noise
        
        SnapShot = randn(D,k)*(1/sqrt(2)) + 1j*randn(D,k);
        
        Xn = Xn * SnapShot; %% k Noise snapshots
        
        
        Noise = (1/sqrt(2)).*(randn(m,k) + 1j*randn(m,k));
        
        Yn = Xn + Noise; % received signal at sensor (final signal model (Ax + n))
        
        %%% MVDR Weight calculatoion
        
        R = (1/k).*Yn*Yn' + eye(m)*0.01; %% Noise covariance matrix
        
        Num = R\A;
        Den = sum(conj(A).*Num);
        
        W = Num./Den; %%% MVDR Weigths
        
        Zn = TwoPassMean((1/k)*sum(abs(W'*Yn).^2,2),2); %%% Output power MVDR  
        ZnMVDR = [ZnMVDR;Zn];
    end
    
    
    %%% Referance signal creation..

    % Ztrue = (1/k)*sum(abs(W'*Xn).^2,2); %% Z true by beamfroming Xn
    % for th = 1:180
    %     for l = 1:D
    %         phase = -(th - theta(l)).^2/(2*eta.^2);
    %         temp(l) = exp(phase);
    %     end
    %     Ztrue(th) = sum(temp);
    % end

    Ztrue = zeros(180,1);
    valid_idx = ceil(theta);
    valid_idx(valid_idx > 180) = 180;
    valid_idx(valid_idx < 1) = 1;
    Ztrue(valid_idx) = 1;

    


    %%% Dset creation

    Xtrain(:,i) = ZnMVDR;
    Ytrain(:,i) = Ztrue;
    disp(i)

end

h5create("Noisy1.h5","/DS1",size(Xtrain))
h5write("Noisy1.h5","/DS1",Xtrain)

h5create("Clear1.h5","/DS2",size(Ytrain))
h5write("Clear1.h5","/DS2",Ytrain)

