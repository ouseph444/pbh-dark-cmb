
import os,sys,json
os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np, pbhrecast_v8 as pr
from concurrent.futures import ProcessPoolExecutor as PE
W=sys.argv[1]   # folder with class_public, planck-lite-py and run_v8_scan
G=np.loadtxt(W+"/class_public/external/heating/Galli_et_al_2013.dat",skiprows=5)
def cfg(w): return pr.Config(blackhawk_dir=W+"/none",class_dir=W+"/class_public",planck_lite_dir=W+"/planck-lite-py",dh_data_dir=W+"/none",work_dir=W+"/"+w,bh_mass_grid=(8.0,18.5,211),E_number=300,T_switch_GeV=0.35,n_workers=2,dh_workers=2,dh_coarsen=12,deposition="darkhistory")
def inj(w,s,M):
    h=np.load(f"{W}/{w}/histories.npz")[pr._tag(s,M)]; return dict(zip(("t","z","M","P_vis","P_dark_inv","P_tot","C_vis"),h),Mi=M)
def job(a):
    w,s,M,mode,cl0,der=a; c=cfg(w); bg=pr.Background(c); tag=f"br{mode}_"+pr._tag(s,M); dep=pr.load_deposition(c,s,M)
    p=pr.write_class_tables(c,bg,inj(w,s,M),dep,tag)
    if mode=="A": p.pop("chi_file"); p["chi_type"]="Galli_2013_file"
    if mode=="B":
        f=c.class_dir+p["chi_file"]; L=open(f).readlines()[:2]; x=np.loadtxt(f,skiprows=2); o=np.argsort(dep["rs"]); xe=np.interp(x[:,0]+1,dep["rs"][o],dep["x"][o,0])
        for k in range(5): x[:,1+k]=np.interp(xe,G[:,0],G[:,1+k])
        with open(f,"w") as h: h.writelines(L); np.savetxt(h,x,fmt="%.8e")
    r,_,_=pr.planck_lite_limit(c,pr.PlanckLite(c),p,tag,f_ref=1e-13,cl0=cl0,derivs_lcdm=der); j=json.load(open(f"{W}/{w}/limits/{pr._tag(s,M)}.json"))["f95"]
    return s,M,mode,r["f95"],j
if __name__=="__main__":
    c=cfg("run_v8_scan"); cl0,der=pr.lcdm_derivs(c); res=[]
    J=[("run_v8_scan",s,M,m,cl0,der) for s,M in (("SM",3e13),("SM",5e13),("SM",8e13),("SM",1.2e14),("DR_scalar_N10",4e13),("DR_scalar_N100",6.5e13),("DR_scalar_N100",1.2e14)) for m in "AB"]
    with PE(2) as ex:
        for r in ex.map(job,J): res.append(r); print("%s %.1e %s f95 %.4e  paper(fast) %.4e"%r,flush=True)
    D={(r[0],r[1],r[2]):r[3] for r in res}
    for s,M in dict.fromkeys((r[0],r[1]) for r in res): print("%s %.1e  with x_e feedback / without = %.3f"%(s,M,D[s,M,"A"]/D[s,M,"B"]),flush=True)
