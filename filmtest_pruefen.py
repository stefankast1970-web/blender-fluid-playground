import sys,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from wasserfilm_test import GPUModel,STEP

OUT=ROOT; cases=[('Ballistisch',False,0,0.,0.),('PBF_grob',False,4,.015,.5),('PBF_ohne_Zusammenhalt',False,4,.015,0.),('PBF_fein',True,4,.015,.5)]
results={}
for name,fine,it,visc,coh in cases:
    t0=time.perf_counter();g=GPUModel();g.filmtest(fine);trace=[g.test_data];gpu=[];gaps=[]
    print(name,g.adapter,flush=True)
    for batch in range(240): # 8 seconds, six fixed steps per sample
        g.advance(6,iterations=it,viscosity=visc,cohesion=coh,pump=0)
        a=g.test_data;trace.append(a);gpu.append(float(g.timings[0]));p=g.positions
        assert np.isfinite(p).all() and np.isfinite(g.velocities).all()
        assert abs(a[92]-(batch+1)*9)<1e-6,(name,'inlet',a[92])
        balance=a[92]-a[93]-g.masses.sum(dtype=np.float64)*.125
        assert abs(balance)<1e-5,(name,'global balance',balance)
        cross=a[:88].reshape(4,22).sum(axis=1)
        assert np.max(abs(cross-a[96:100]))<1e-5,(name,'gauge balance',cross,a[96:100])
        if batch>=60 and batch%15==14:
            x,z=np.meshgrid(np.linspace(-.8,.8,81),np.linspace(1.,4.,151));query=np.c_[x.ravel(),z.ravel()]
            dist=np.concatenate([np.sqrt(((q[:,None,:]-p[None,:,[0,2]])**2).sum(axis=2)).min(axis=1) for q in np.array_split(query,60)])
            gaps.append([float(np.mean(dist>.05)),float(np.mean(dist>.10)),float(np.max(dist))])
        if batch%60==59:print(name,f'{(batch+1)/30:.0f}s',g.count,'balance',balance,flush=True)
    trace=np.array(trace);np.savez_compressed(OUT/f'Filmtest_{name}.npz',trace=trace,positions=g.positions.copy(),velocities=g.velocities.copy(),masses=g.masses)
    # Non-overlapping half-second windows after 2 seconds.
    windows=np.diff(trace[60:241:15,:88],axis=0).reshape(-1,4,22)/.5
    flux=windows.sum(axis=2);interior=windows[:,:,3:19]
    cv=interior.std(axis=2)/interior.mean(axis=2)
    results[name]={'particles':g.count,'source_kg_s':270,'mean_flux_kg_s':flux.mean(axis=0).tolist(),'std_flux_kg_s':flux.std(axis=0).tolist(),'interior_flux_cv':cv.mean(axis=0).tolist(),'outside_fraction':(windows[:,:,[0,21]].sum(axis=(0,2))/windows.sum(axis=(0,2))).tolist(),'sampling_gaps_5cm_10cm_max_m':np.mean(gaps,axis=0).tolist(),'gpu_ms_per_6steps_median':float(np.median(gpu[60:])),'mass_balance_error_kg':float(balance),'gauge_balance_max_error_kg':float(np.max(abs(cross-a[96:100]))),'elapsed_s':time.perf_counter()-t0}
    if it==0:
        # All trajectories retain source x/y, no artificial lateral motion.
        v=g.velocities
        assert abs(v[:,:2]).max()<1e-7
        p=g.positions;dx=.025 if fine else .05
        assert np.max(abs((p[:,0]+1)/dx-.5-np.round((p[:,0]+1)/dx-.5)))<1e-4
    print(json.dumps(results[name],indent=2),flush=True);g.close()
OUT.joinpath('Filmtest_Ergebnisse.json').write_text(json.dumps({'seconds':8,'warmup_seconds':2,'dt':STEP,'density_kg_m3':1000,'width_m':2,'depth_m':.15,'initial_speed_m_s':.9,'source_kg_s':270,'gauges_z_m':[4,3,2,1],'cases':results},indent=2),encoding='utf-8')
