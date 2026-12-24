function dt=spatialWaveActivationDelay(c,threshold,r,p,a,K,flag)
%SPATIALWAVEACTIVATIONDELAY Time for an active component to reach a count.
%   Compute the time integral of 1/f(C) between the current count c and
%   threshold. Each growth equation is autonomous until the next activation.
%   Inf means no finite crossing. The caller handles a threshold already met.
%   The calculation never samples the incidence or changes observation times.
%
%   See also modifiedLogisticGrowthPatch, simulateSpatialWave

dt=Inf;
if c>=threshold, dt=0; return; end
if r<=0, return; end
if flag==0
    if p==0
        dt=(threshold-c)/r;
    elseif c>0
        d=log1p((threshold-c)/c);
        if p==1
            dt=d/r;
        else
            dt=c^(1-p)*expm1((1-p)*d)/((1-p)*r);
        end
    end
    return
end
% A positive growth rate approaches the capacity asymptotically.
if threshold>=K, return; end
if flag==5
    if c>0
        dt=log1p(log1p((threshold-c)/c)/log1p((K-threshold)/threshold))/r;
    end
    return
end
if flag==1 || flag==3, a=1; end
if flag==3 || flag==4, p=1; end
if a<=0 || (c==0 && p>0), return; end

if p==0
    % w = -log(1-C/K) stays regular even at a zero initial count.
    w0=log1p(c/(K-c));
    w1=log1p(threshold/(K-threshold));
    if a==1
        dt=(w1-w0)*K/r;
        return
    end
    integrand=@(w) (K/r).*exp(-w)./(-expm1(a.*log1p(-exp(-w))));
    dt=integrateDelay(integrand,w0,w1);
    return
end

% v = log(z/(1-z)), z = (C/K)^a. Hence dC/f(C) = C^(1-p) dv/(a*r).
% The transformation removes the pole near capacity. Use log1p and expm1
% to keep accuracy for values close to K and very small Richards exponents.
logz=-a*log1p((K-[c threshold])./[c threshold]);
v=logz-log(-expm1(logz));
if p==1
    dt=(v(2)-v(1))/(a*r);
else
    % log(1+exp(-v)) evaluated without overflow.
    logC=@(u) log(K)-(max(-u,0)+log1p(exp(-abs(u))))./a;
    integrand=@(u) exp((1-p).*logC(u))./(a*r);
    dt=integrateDelay(integrand,v(1),v(2));
end
end

function dt=integrateDelay(f,lo,hi)
[dt,err]=quadgk(f,lo,hi,'AbsTol',1e-12,'RelTol',1e-10);
if ~isreal(dt) || ~isfinite(dt) || dt<0 || ~isfinite(err) || err>max(1e-12,1e-10*dt)
    error('SpatialWave:IncompleteIntegration','Could not locate the activation time accurately.');
end
end
