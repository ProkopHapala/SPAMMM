"""Ring/lattice measurement on a REGISTERED geometry — generic algorithms.

All functions take geometry dicts / image arrays as arguments; nothing here
knows about experiments, stacks or output folders.
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, shift as image_shift
from scipy.signal import find_peaks
from scipy.optimize import least_squares, differential_evolution
from scipy.interpolate import BSpline



def prepare_rim_cut(stack, row=8, halfwidth=2,overrides=None,effective_voltages=None,axis=0):
    """High-pass one registered x-V cut and detect independent subpixel ridges.

    axis=0 (default): band of image rows -> x-V cut (averaged over rows).
    axis=1: band of image columns -> y-V cut (averaged over columns)."""
    files=sorted(Path(stack).glob('*mv.txt'),key=lambda p:int(p.stem[:-2]))
    runs=np.split(files,np.flatnonzero(np.diff([int(p.stem[:-2]) for p in files])!=10)+1)
    files=max(runs,key=len)          # longest contiguous 10 mV run; drops isolated maps (e.g. 1000mv.txt)
    volts=np.array([int(p.stem[:-2])/1000 for p in files])
    if not np.allclose(np.diff(volts),.01,atol=1e-8):raise ValueError('Expected contiguous 10 mV derived stack; do not span the isolated map')
    overrides={} if overrides is None else overrides
    sl=(slice(max(0,row-halfwidth),row+halfwidth+1),slice(None)) if axis==0 else (slice(None),slice(max(0,row-halfwidth),row+halfwidth+1))
    raw=np.array([(overrides[int(p.stem[:-2])] if int(p.stem[:-2]) in overrides else np.loadtxt(p))[sl].mean(axis=axis) for p in files])
    if effective_voltages is not None:volts=np.array([effective_voltages.get(round(v*1000),v) for v in volts])
    hp=raw-gaussian_filter1d(raw,6.,axis=1);hp-=np.median(hp,axis=1,keepdims=True)
    smooth=gaussian_filter1d(hp,.55,axis=1);points=[]
    hxx=gaussian_filter(hp,(.8,.8),order=(0,2));hxv=gaussian_filter(hp,(.8,.8),order=(1,1))
    for k,a in enumerate(smooth):
        noise=1.4826*np.median(abs(a-np.median(a)));scale=np.percentile(a,99)
        if scale<=0 or noise<=0:raise ValueError('No positive rim contrast')
        ids,properties=find_peaks(a,prominence=max(noise,.12*scale),height=max(1.5*noise,.15*scale),distance=3)
        for j in ids:
            den=a[j-1]-2*a[j]+a[j+1];offset=np.clip(.5*(a[j-1]-a[j+1])/den,-.5,.5) if den<0 else 0.
            slope=-hxv[k,j]/hxx[k,j]/.01 if hxx[k,j]<-1e-20 else np.nan
            points.append([j+offset,volts[k],a[j]/scale,k,slope])
    return volts,raw,hp,np.array(points),files


def periodic_ridge_families(points, origin, pitch):
    """Group same-voltage replicas by local tangent, never link voltage rows."""
    groups=[]
    wrap=lambda x:(x+pitch/2)%pitch-pitch/2
    for v in np.unique(points[:,1]):
        for sign in [-1,1]:
            a=points[(points[:,1]==v)&np.isfinite(points[:,4])&(sign*points[:,4]>8)&(sign*points[:,4]<350)&(points[:,2]>.18)]
            if not len(a):continue
            phases=wrap(a[:,0]-origin);remaining=set(range(len(a)))
            while remaining:
                j=max(remaining,key=lambda j:sum(abs(wrap(phases[list(remaining)]-phases[j]))<2.5))
                ids=np.array([k for k in remaining if abs(wrap(phases[k]-phases[j]))<2.5]);remaining-=set(ids.tolist())
                if len(ids)<2:continue
                weights=np.minimum(a[ids,2],1.)
                phase=wrap(phases[j]+np.average(wrap(phases[ids]-phases[j]),weights=weights))
                groups.append([phase,v,sign,len(ids),float(weights.mean()),float(np.median(a[ids,4]))])
    return np.array(groups)


def rim_contact_voltage(p,pitch):
    A,V0,s,delta,q=p;y=(pitch/(2*A))**2
    discriminant=1+4*q*y
    return V0+2*y/(1+np.sqrt(discriminant)) if discriminant>0 else np.nan


def tilted_rim_curve(p, v, sign, pitch=None,occupation=None):
    """x-x_site = s*(V-V0) +/- A*sqrt(tau*(1+q*tau)).

    tau=V-V0 for the negative-slope family, V-V0-DeltaV for
    its occupation-offset positive-slope partner. q is one globally smooth
    departure from a paraboloid. Values before the shifted onset are NaN.
    """
    A,V0,s,delta,q=p;v=np.asarray(v);n=(1. if sign>0 else 0.) if occupation is None else np.asarray(occupation)
    tau=v-V0-n*delta
    r2=A*A*tau*(1+q*tau);r=np.sqrt(np.maximum(r2,0.));x=s*(v-V0)+sign*r
    x=np.where((tau>0)&(r2>0),x,np.nan)
    if pitch is not None:x=(x+pitch/2)%pitch-pitch/2
    return x


def tilted_contact_curve(p,v,sign,pitch,periodic=False,gap=0.):
    v=np.asarray(v);contact=rim_contact_voltage(p,pitch)
    x=tilted_rim_curve(p,v,sign,occupation=(v>contact).astype(float))
    if periodic:x=(x+pitch/2)%pitch-pitch/2
    if gap>0 and abs(p[3])>1e-6:x=np.where(abs(v-contact)<gap,np.nan,x)
    return x


def fit_tilted_rim_families(groups,pitch,seed=30):
    """Robust joint fit to replica-supported ridges, with automatic global starts."""
    data=groups.copy();wrap=lambda x:(x+pitch/2)%pitch-pitch/2
    # Count once per voltage/family; replicas measure support, not independent data.
    weights=np.minimum(data[:,3],4)*data[:,4]
    for sign in [-1,1]:
        mask=data[:,2]==sign
        if mask.sum()<8:raise ValueError('Insufficient coherent opposite-slope branches')
        weights[mask]/=weights[mask].sum()
    lower=np.array([15.,1.15,-120.,-.25,-.3]);upper=np.array([160.,1.599,60.,.5,2.])
    anchor_v=float(data[data[:,2]<0,1].min())
    def anchor_penalty(p):
        x=float(tilted_rim_curve(p,anchor_v,-1))
        if not np.isfinite(x):return np.array([100.,100.])
        # At the first frame the visible isolated rim belongs to the nearest
        # registered molecule, not a site one or two periods away.
        return 20*np.array([max(0.,-pitch/2-x),max(0.,x)])
    def residual(p,indices=None):
        a=data if indices is None else data[indices];pred=np.empty(len(a))
        contact=rim_contact_voltage(p,pitch);occupation=(a[:,1]>contact).astype(float)
        for sign in [-1,1]:
            use=a[:,2]==sign;pred[use]=tilted_rim_curve(p,a[use,1],sign,occupation=occupation[use])
            # Within one-and-a-half voltage samples of contact, state identity
            # is unresolved: assign to either offset surface, without joining.
            ambiguous=use&(abs(a[:,1]-contact)<.015)
            if ambiguous.any():
                values=np.array([tilted_rim_curve(p,a[ambiguous,1],sign,occupation=n) for n in [0,1]])
                distances=abs(wrap(values-a[ambiguous,0]));distances[~np.isfinite(values)]=np.inf
                pred[ambiguous]=np.take_along_axis(values,np.argmin(distances,axis=0)[None],axis=0)[0]
        invalid=~np.isfinite(pred);pred[invalid]=a[invalid,0]+pitch/2
        d=wrap(pred-a[:,0]);d[invalid]=pitch/2
        return d
    def fit_mode(free_q,free_delta):
        free=[0,1,2]+([3] if free_delta else [])+([4] if free_q else [])
        def unpack(x):
            p=np.zeros(5);p[free]=x;return p
        def objective(x):
            p=unpack(x);r=residual(p);return float(np.sum(weights*np.minimum(r*r,36))+np.sum(anchor_penalty(p)**2))
        rng_init=np.random.default_rng(seed);population=rng_init.uniform(lower[free],upper[free],size=(20*len(free),len(free)))
        if fits:
            seed_p=np.array(fits['no_offset']['parameters']);population[0]=seed_p[free]
            for j,delta in enumerate([-.06,-.03,-.01,.01,.03,.06],1):
                q=seed_p.copy();q[3]=delta;population[j]=q[free]
        opt=differential_evolution(objective,list(zip(lower[free],upper[free])),seed=seed,init=population,maxiter=500,tol=1e-8,polish=False,workers=1)
        p=unpack(opt.x);best_p=p.copy();best_cost=objective(p[free])
        if fits and objective(seed_p[free])<best_cost:p=seed_p.copy();best_p=p.copy();best_cost=objective(p[free])
        for _ in range(4):
            r=residual(p);inside=abs(r)<3.5
            refined=least_squares(lambda x:np.r_[residual(unpack(x))[inside]*np.sqrt(weights[inside]*len(data)),anchor_penalty(unpack(x))],p[free],bounds=(lower[free],upper[free]),loss='soft_l1',f_scale=.7,max_nfev=1000)
            p=unpack(refined.x)
            cost=objective(p[free])
            if cost<best_cost:best_cost=cost;best_p=p.copy()
        p=best_p
        r=residual(p);inside=abs(r)<3.5
        return dict(parameters=p.tolist(),free_parameters=len(free),robust_loss=float(np.sum(weights*np.minimum(r*r,36))),n_groups=int(len(data)),n_inlier_groups=int(inside.sum()),inlier_rms_px=float(np.sqrt(np.mean(r[inside]**2))),inlier_mask=inside.tolist(),residual_px=r.tolist(),optimizer_success=bool(refined.success))
    fits={}
    for name,q,d in [('no_offset',False,False),('offset_parabola',False,True),('offset_smooth',True,True)]:
        fits[name]=fit_mode(q,d);print('Analytic branch fit',name,fits[name]['parameters'],'RMS',fits[name]['inlier_rms_px'],'support',fits[name]['n_inlier_groups'],flush=True)
    # Use the smooth correction only if total robust loss improves by >=10%.
    name='offset_smooth' if fits['offset_smooth']['robust_loss']<.9*fits['offset_parabola']['robust_loss'] else 'offset_parabola'
    best=fits[name];p=np.array(best['parameters']);inside=np.array(best['inlier_mask']);indices=np.flatnonzero(inside);rng=np.random.default_rng(seed)
    samples=[]
    free=[0,1,2,3]+([4] if name=='offset_smooth' else [])
    for _ in range(80):
        # Voltage-block resampling retains dependence within neighboring frames.
        blocks=np.floor((data[indices,1]-1.6)/.05).astype(int);unique=np.unique(blocks);draw=rng.choice(unique,len(unique),replace=True);ids=np.concatenate([indices[blocks==b] for b in draw])
        def unpack(x):
            q=p.copy();q[free]=x;return q
        opt=least_squares(lambda x:np.r_[residual(unpack(x),ids),anchor_penalty(unpack(x))],p[free],bounds=(lower[free],upper[free]),loss='soft_l1',f_scale=.7,max_nfev=300)
        if opt.success:samples.append(unpack(opt.x))
    return dict(selected_model=name,models=fits,parameter_order=['A_px_per_sqrtV','V0_V','tilt_px_per_V','DeltaV_V','smooth_q_per_V'],bootstrap_parameters=np.asarray(samples).tolist(),bootstrap_percentiles_16_50_84=np.percentile(samples,[16,50,84],axis=0).tolist(),parameter_bounds=[lower.tolist(),upper.tolist()])


def sites_px(geo, shape, margin=170, basis_sel=None):
    """All lattice site positions in px incl. off-screen centers within margin.
    basis_sel: optional list of basis indices - selects e.g. only the ring-bearing sublattice."""
    cell = np.array(geo['cell_A']); basis = np.atleast_2d(geo['basis_A'])
    if basis_sel is not None: basis = basis[basis_sel]
    T = np.array(geo['screen_transform_xy_to_image']); sc = geo['pixels_per_A']; o = np.array(geo['origin_pixel'])
    sites = np.array([b + i * cell[0] + j * cell[1] for b in basis for j in range(-4, 5) for i in range(-4, 5)])[:, :2]
    p = sites @ T * sc + o
    inside = (p[:, 0] > -margin) & (p[:, 0] < shape[1] + margin) & (p[:, 1] > -margin) & (p[:, 1] < shape[0] + margin)
    return p[inside]


def finite_highpass(image,sigma):
    valid=np.isfinite(image);weight=gaussian_filter(valid.astype(float),sigma)
    numerator=gaussian_filter(np.where(valid,image,0.),sigma)
    blurred=np.divide(numerator,weight,out=np.full_like(numerator,np.nan),where=weight>0)
    return np.where(valid,image-blurred,np.nan)


def initial_frame_registration(current_source):
    """Infer the anomalous first-frame y registration, preserving real x drift."""
    from skimage.registration import phase_cross_correlation
    source=Path(current_source);images={mv:np.loadtxt(source/f'{mv}mv.txt') for mv in range(1600,1671,10)};measurements=[]
    for a in range(1600,1661,10):
        x=finite_highpass(images[a],12);y=finite_highpass(images[a+10],12)
        offset,error,_=phase_cross_correlation(x,y,upsample_factor=20,normalization=None)
        measurements.append(dict(first_mV=a,second_mV=a+10,shift_yx_px=offset.tolist(),normalized_error=float(error)))
    ordinary=float(np.median([m['shift_yx_px'][0] for m in measurements[1:]]));excess=measurements[0]['shift_yx_px'][0]-ordinary
    corrected=image_shift(images[1600],[-excess,0.],order=3,mode='constant',cval=np.nan,prefilter=True)
    derivatives={1600:(images[1610]-corrected)/.01,1610:(images[1620]-corrected)/.02}
    provenance=dict(adjacent_frame_measurements=measurements,ordinary_y_step_px=ordinary,first_frame_excess_y_px=float(excess),applied_first_frame_shift_yx_px=[float(-excess),0.],x_shift_applied=False,interpolation='Cubic interpolation of first current frame only; pixels outside measured FOV are NaN, never wrapped or filled.',derivative_effective_voltages_V={'1600':1.605,'1610':1.610},explanation='First raw current frame is an outlier in y registration. Its excess y displacement is removed relative to the median subsequent adjacent-frame y shift. The regular x motion is retained. Only the two derivatives containing 1600mV are recomputed.')
    return derivatives,corrected,provenance


def fold_registered_currents(images,geo,nx=120,remove_plane=True):
    """Average identical complete unit-cell crops, without rotations/reflections.

    Use the SAME six interior cells and positive currents at every bias. Fit
    a global acquisition plane from differences of whole-cell means only;
    never fit/subtract periodic molecular Fourier components. The operation is
    linear, so voltage differentiation commutes with this fixed-cell average.
    Returned current retains its measured positive baseline, in input units.
    """
    images=np.asarray(images,float);H,W=images.shape[-2:]
    cell=np.array(geo['cell_A']);scale=geo['pixels_per_A']
    pitch=np.array([np.linalg.norm(cell[1]),np.linalg.norm(cell[0])])*scale
    ny=int(round(nx*pitch[1]/pitch[0]));step=pitch/np.array([nx,ny])
    gx=(np.arange(nx)+.5)*step[0]-pitch[0]/2;gy=(np.arange(ny)+.5)*step[1]-pitch[1]/2
    xx,yy=np.meshgrid(gx,gy);centers=sites_px(geo,(H,W),margin=0,basis_sel=[0])
    centers=centers[np.all(centers-pitch/2>=0,axis=1)&np.all(centers+pitch/2<np.array([W-1,H-1]),axis=1)]
    if len(centers)<4:raise ValueError('Need at least four complete registered cells')
    design=np.c_[np.ones(len(centers)),centers-centers.mean(axis=0)]
    if np.linalg.matrix_rank(design)<3:raise ValueError('Complete cells do not span both image directions')
    means=[];medians=[];spreads=[];planes=[]
    for image in images:
        patches=np.array([map_coordinates(image,[(c[1]+yy).ravel(),(c[0]+xx).ravel()],order=1,mode='constant',cval=np.nan).reshape(ny,nx) for c in centers])
        if not np.isfinite(patches).all():raise ValueError('Unmeasured pixel in a selected complete cell')
        fit=np.linalg.lstsq(design,patches.mean(axis=(1,2)),rcond=None)[0]
        if remove_plane:
            displacement=centers-centers.mean(axis=0)
            patches=patches-fit[1]*(xx[None]+displacement[:,0,None,None])-fit[2]*(yy[None]+displacement[:,1,None,None])
        if np.min(patches)<=0:raise ValueError('Plane leveling would produce nonpositive current; inspect preprocessing')
        means.append(patches.mean(axis=0));medians.append(np.median(patches,axis=0));spreads.append(patches.std(axis=0,ddof=1)/np.sqrt(len(centers)));planes.append(fit)
    return dict(mean=np.array(means),median=np.array(medians),standard_error=np.array(spreads),plane_coefficients=np.array(planes),gx=gx,gy=gy,step_xy=step,pitch=pitch,cell_centers_px=centers)


def current_jump_vectors(image,step_xy,base_sigma=1.):
    """Signed local step-height vectors, suppressing smooth modulation.

    Three Gaussian derivatives, widths s,2s,4s and weights 1,-1.25,.25,
    cancel both zeroth and second scale moments. Thus smooth spatial trends
    contribute much less than an abrupt current jump. An ideal straight step
    has the input step height at its center. This is an EDGE signal, not I.
    """
    widths=base_sigma*np.array([1.,2.,4.]);weights=np.array([1.,-1.25,.25]);dx,dy=step_xy
    vector=[]
    for axis,order,spacing in [(0,(0,1),dx),(1,(1,0),dy)]:
        derivative=sum(w*gaussian_filter(np.asarray(image,float),(s/dy,s/dx),order=order,mode='wrap')/spacing for s,w in zip(widths,weights))
        vector.append(derivative*np.sqrt(2*np.pi)/np.sum(weights/widths))
    return np.array(vector)


def sharp_ridge_signal(image,step_xy,base_sigma=1.):
    """Signed compact ridge feature. Negative lobes are filter contrast, not NDR."""
    dx,dy=step_xy
    return sum(w*gaussian_filter(np.asarray(image,float),(s/dy,s/dx),mode='wrap') for s,w in zip(base_sigma*np.array([1.,2.,4.]),[1.,-1.25,.25]))


def local_current_steps(image,step_xy,window=5.,edge_width=.8):
    """Local smooth polynomial + sharp step fits, without any circle template.

    Directions come from the signed multiscale current derivative. Along each
    direction fit I(s)=b0+b1*s+b2*s²+Delta*smoothed_step(s). Report both Delta
    and explained discontinuity contrast; weak fits are not called current.
    """
    from scipy.special import erf
    dx,dy=step_xy;image=np.asarray(image,float);ny,nx=image.shape
    vector=current_jump_vectors(image,step_xy);norm=np.linalg.norm(vector,axis=0)
    normal=vector/np.maximum(norm,1e-30);yy,xx=np.indices(image.shape)
    s=np.linspace(-window,window,21);h=.5*(1+erf(s/(np.sqrt(2)*edge_width)))
    B=np.c_[np.ones(len(s)),s,s*s,h];pinv=np.linalg.pinv(B)
    profiles=np.array([map_coordinates(image,[yy+t*normal[1]/dy,xx+t*normal[0]/dx],order=1,mode='grid-wrap') for t in s])
    coefs=np.einsum('ij,jyx->iyx',pinv,profiles)
    residual=profiles-np.einsum('ij,jyx->iyx',B,coefs)
    h_res=h-B[:,:3]@np.linalg.lstsq(B[:,:3],h,rcond=None)[0]
    contrast=coefs[3]**2*np.sum(h_res*h_res)
    quality=contrast/np.maximum(contrast+np.sum(residual*residual,axis=0),1e-60)
    strength=np.abs(coefs[3])*quality**3
    return dict(step_height=coefs[3],quality=quality,strength=strength,normal_xy=normal,
                polynomial=coefs[:3],fit_rms=np.sqrt(np.mean(residual*residual,axis=0)))


def periodic_xy_template(image,centers,extent=112.,step=.5):
    """Median registered molecular replicas, retaining weak angular sectors.

    Coordinates remain relative to fixed basis-0 sites; no individual recentring.
    """
    grid=np.arange(-extent,extent+step/2,step);xx,yy=np.meshgrid(grid,grid);values=[]
    highpass=finite_highpass(image,12.)
    for center in centers:
        x=xx+center[0];y=yy+center[1];ok=(x>=0)&(x<=image.shape[1]-1)&(y>=0)&(y<=image.shape[0]-1)
        a=map_coordinates(highpass,[y,x],order=1,mode='constant',cval=np.nan);a[~ok]=np.nan;values.append(a)
    values=np.array(values);count=np.isfinite(values).sum(axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);template=np.nanmedian(values,axis=0)
    template[count<3]=np.nan
    return grid,template,count


def elliptic_surface_basis(v,derivative=0):
    knots=np.array([1.58]*4+[1.66,1.76,1.95,2.2]+[2.5]*4)
    spline=BSpline(knots,np.eye(len(knots)-4),3,extrapolate=True)
    return spline(v,nu=derivative)


def elliptic_surface_values(parameters,v,delta,contact):
    """A smooth elliptical section at every V, including both sides by construction.

    Parameters: 8 spline coefficients each for R²/1000, center x and center y,
    then two constant anisotropy coefficients. The geometry itself stays fixed.
    """
    p=np.asarray(parameters);v=np.asarray(v);effective=v-delta*(v>contact)
    radius2=elliptic_surface_basis(effective)@p[:8]*1000
    bx=elliptic_surface_basis(v);cx=bx@p[8:16];cy=bx@p[16:24]
    e,b=p[24:26];L=np.array([[np.exp(e),0.],[b,np.exp(-e)]]);H=L.T@L
    return radius2,np.column_stack([np.atleast_1d(cx),np.atleast_1d(cy)]),H


def trace_elliptic_template_ridges(templates,grid,volts,p,delta,contact,window=5.,nangle=144):
    """Measure each angular sector locally; no global brightness threshold."""
    angles=np.arange(nangle)*2*np.pi/nangle;unit=np.column_stack([np.cos(angles),np.sin(angles)]);step=.12
    relative=np.arange(-window,window+step/2,step);radius2,centers,H=elliptic_surface_values(p,volts,delta,contact)
    points=[];diagnostics=[]
    for k,v in enumerate(volts):
        if radius2[k]<=0:raise ValueError('Nonpositive surface radius')
        predicted=np.sqrt(radius2[k]/np.einsum('ai,ij,aj->a',unit,H,unit));r=predicted[:,None]+relative
        xy=centers[k]+unit[:,None,:]*r[:,:,None]
        vals=map_coordinates(templates[k],[(xy[:,:,1]-grid[0])/(grid[1]-grid[0]),(xy[:,:,0]-grid[0])/(grid[1]-grid[0])],order=1,mode='constant',cval=np.nan)
        vals=gaussian_filter1d(vals,.30/step,axis=1);finite=np.isfinite(vals).all(axis=1)
        idx=np.nan_to_num(vals,nan=-np.inf).argmax(axis=1);valid=finite&(idx>2)&(idx<len(relative)-3)
        j=np.clip(idx,1,len(relative)-2);a=np.arange(nangle);left,mid,right=vals[a,j-1],vals[a,j],vals[a,j+1]
        den=left-2*mid+right;shift=np.divide(.5*(left-right),den,out=np.zeros_like(mid),where=den<0);rr=predicted+relative[j]+np.clip(shift,-1,1)*step
        prominence=mid-np.maximum(vals[:,0],vals[:,-1]);valid&=prominence>0
        for a in np.flatnonzero(valid):
            point=centers[k]+unit[a]*rr[a];points.append([v,*point,angles[a],k,prominence[a],rr[a]-predicted[a]])
        diagnostics.append(dict(voltage_V=float(v),valid_fraction=float(valid.mean()),quadrant_fraction=[float(valid[(angles>=q*np.pi/2)&(angles<(q+1)*np.pi/2)].mean()) for q in range(4)]))
    return np.array(points),diagnostics


def elliptic_normal_residual(p,points,delta,contact):
    r2,center,H=elliptic_surface_values(p,points[:,0],delta,contact);u=points[:,1:3]-center
    return (np.einsum('ni,ij,nj->n',u,H,u)-r2)/(2*np.linalg.norm(u@H,axis=1))


def fit_elliptic_surface(templates,grid,volts,old_parameters):
    """Joint smooth 3D geometric fit; equal angular and voltage representation."""
    A,V0,s,delta,q=old_parameters;pitch=11.57*5.19;contact=rim_contact_voltage(old_parameters,pitch)
    collocation=np.linspace(1.58,2.5,80);basis=elliptic_surface_basis(collocation)
    effective=collocation-delta*(collocation>contact);tau=effective-V0
    p=np.r_[np.linalg.lstsq(basis,A*A*tau*(1+q*tau)/1000,rcond=None)[0],np.linalg.lstsq(basis,s*(collocation-V0),rcond=None)[0],np.zeros(8),0.,0.]
    original=p.copy();lower=np.r_[np.full(8,-2.),np.full(16,-100.),-.3,-.5];upper=np.r_[np.full(8,20.),np.full(16,100.),.3,.5]
    smooth_v=np.linspace(1.6,2.49,80);d2=elliptic_surface_basis(smooth_v,2);d1=elliptic_surface_basis(smooth_v,1)
    history=[]
    for iteration,window in enumerate([6.,4.,3.]):
        points,coverage=trace_elliptic_template_ridges(templates,grid,volts,p,delta,contact,window)
        if len(points)<500:raise ValueError('Insufficient angularly distributed XY ridges')
        weights=np.ones(len(points))
        for k in range(len(volts)):
            for quadrant in range(4):
                mask=(points[:,4]==k)&(points[:,3]>=quadrant*np.pi/2)&(points[:,3]<(quadrant+1)*np.pi/2)
                if mask.any():weights[mask]=np.sqrt(36/mask.sum())
        # Give the explicitly closed low-voltage contours greater weight.
        weights[points[:,0]<=1.7]*=1.8
        def residual(x):
            data=elliptic_normal_residual(x,points,delta,contact)*weights
            reg=np.r_[d2@x[:8]*1000/18000*.6,d2@x[8:16]/100*.6,d2@x[16:24]/100*.6]
            radii,_,_=elliptic_surface_values(x,smooth_v,delta,contact)
            constraints=np.r_[np.minimum(radii,0)/20,np.minimum(d1@x[:8]*1000,0)/100]
            return np.r_[data,reg,constraints]
        opt=least_squares(residual,p,bounds=(lower,upper),loss='soft_l1',f_scale=.5,x_scale='jac',max_nfev=350,ftol=1e-8,xtol=1e-8)
        p=opt.x;r=elliptic_normal_residual(p,points,delta,contact)
        history.append(dict(iteration=iteration,n_ridges=len(points),rms_px=float(np.sqrt(np.mean(r*r))),median_abs_px=float(np.median(abs(r))),optimizer_success=bool(opt.success)))
        print('Joint elliptical surface',history[-1],flush=True)
    points,coverage=trace_elliptic_template_ridges(templates,grid,volts,p,delta,contact,3.)
    weights=np.ones(len(points))
    for k in range(len(volts)):
        for quadrant in range(4):
            mask=(points[:,4]==k)&(points[:,3]>=quadrant*np.pi/2)&(points[:,3]<(quadrant+1)*np.pi/2)
            if mask.any():weights[mask]=np.sqrt(36/mask.sum())
    weights[points[:,0]<=1.7]*=1.8
    circular=least_squares(lambda x:residual(np.r_[x,0.,0.]),p[:24],bounds=(lower[:24],upper[:24]),loss='soft_l1',f_scale=.5,x_scale='jac',max_nfev=300)
    cp=np.r_[circular.x,0.,0.];cr=elliptic_normal_residual(cp,points,delta,contact)
    history[-1]['circular_control']=dict(parameters=cp.tolist(),rms_same_measured_ridges_px=float(np.sqrt(np.mean(cr*cr))),optimizer_success=bool(circular.success))
    return p,original,points,coverage,history,delta,contact


def radial_profile(img, centers, rmax=160, nang=48):
    """Mean image intensity on circles of radius r around each center; averaged over
    centers weighted by in-image arc coverage. Returns r array, profile, per-site coverage."""
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    rs = np.arange(5, rmax); th = np.linspace(0, 2 * np.pi, nang, endpoint=False)
    prof = np.zeros(len(rs)); wsum = np.zeros(len(rs)); cov = np.zeros(len(centers))
    for k, c in enumerate(centers):
        xs = c[0] + np.outer(rs, np.cos(th)); ys = c[1] + np.outer(rs, np.sin(th))
        ok = (xs >= 0) & (xs < img.shape[1] - 1) & (ys >= 0) & (ys < img.shape[0] - 1)
        w = ok.mean(axis=1); cov[k] = w.mean()
        vals = np.where(ok, map_coordinates(img, [ys, xs], order=1, mode='constant'), 0.)
        prof += (vals * ok).sum(axis=1) * 0 + (vals.sum(axis=1))          # sum over angles
        wsum += ok.sum(axis=1)
    good = wsum > 8
    out = np.full(len(rs), np.nan); out[good] = prof[good] / wsum[good]
    return rs, out, cov
