import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
import sys; os.chdir(sys.argv[1] if len(sys.argv)>1 else 'ixion_lean'); OUT=os.path.abspath(os.path.dirname(__file__)+'/..')+'/'
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.3})
def L(n):
    d=np.genfromtxt(f'rzpic_{n}_output/circuit.csv',delimiter=',',names=True)
    # restarts append rows that overlap earlier ones: keep the last row written for each step
    _,idx=np.unique(d['step'][::-1],return_index=True); return d[::-1][idx]
E=lambda n: np.load(f'rzpic_{n}_output/erosion.npz')
def sm(y,k=25): return np.convolve(y,np.ones(k)/k,mode='same')
P='20us_v31_c2m1450_shield_'
MAT=[('Ag',0.121,P+'mat_ag','#6b7280'),('Cu',0.096,'25us_v31_c2m1450_shield_z96_r8k','#b45309'),('Au',0.067,P+'mat_au','#ca8a04'),('Pt',0.032,P+'mat_pt','#2563eb')]
def save(f,n): f.savefig(OUT+n+'.png',dpi=200,bbox_inches='tight'); f.savefig(OUT+n+'.pdf',bbox_inches='tight'); plt.close(f)
def ss(d,a=18,b=20): m=(d['t_us']>a)&(d['t_us']<=b); return d['V_target'][m].mean(),d['V_target'][m].std(),d['I_filt_mA'][m].mean(),d['I_filt_mA'][m].std()
# 19 materials V(t), I(t)
f,ax=plt.subplots(1,2,figsize=(11,3.8))
for n,g,run,c in MAT:
    d=L(run); ax[0].plot(d['t_us'],d['V_target'],c=c,lw=1.3,label=f'{n} (γ = {g})'); ax[1].plot(d['t_us'],d['I_filt_mA'],c=c,lw=1.3)
ax[0].set(xlabel='time (µs)',ylabel='target voltage (V)',xlim=(0,25),ylim=(150,620)); ax[1].set(xlabel='time (µs)',ylabel='discharge current (mA)',xlim=(0,25),ylim=(0,60))
ax[0].legend(frameon=False); f.suptitle('Target material study: ignition and settling (600 V supply, 8 kΩ ballast)',fontweight='bold',x=0.01,ha='left')
save(f,'19_material_discharge_vs_time')
# 20 V and I vs gamma
f,ax=plt.subplots(1,2,figsize=(10,3.6)); rows=[]
for n,g,run,c in MAT:
    V,sV,I,sI=ss(L(run)); rows.append((n,g,V,sV,I,sI))
    ax[0].errorbar(g,V,yerr=sV,fmt='o',c=c,ms=8,capsize=3); ax[0].annotate(n,(g,V),xytext=(7,4),textcoords='offset points',fontweight='bold',color=c)
    ax[1].errorbar(g,I,yerr=sI,fmt='o',c=c,ms=8,capsize=3); ax[1].annotate(n,(g,I),xytext=(7,4),textcoords='offset points',fontweight='bold',color=c)

ax[0].set(xlabel='secondary-electron yield γ',ylabel='target voltage (V)',xlim=(0.02,0.135)); ax[1].set(xlabel='secondary-electron yield γ',ylabel='discharge current (mA)',xlim=(0.02,0.135))
f.suptitle('Operating point vs target material (mean ± std over 18–20 µs)',fontweight='bold',x=0.01,ha='left'); save(f,'20_material_operating_point')
# 21 erosion materials
f,ax=plt.subplots(figsize=(6.5,3.8))
for n,g,run,c in MAT:
    e=E(run); r=0.5*(e['r_edges_m'][1:]+e['r_edges_m'][:-1])*1e3; ax.plot(r,e['ions']/e['ions'].max(),c=c,lw=1.6,label=n)
ax.axvline(50,c='k',lw=0.8,ls=':'); ax.text(49,1.02,'target edge',ha='right',fontsize=8)
ax.set(xlabel='radius r (mm)',ylabel='ion flux to target (normalised)',xlim=(0,60),ylim=(0,1.08)); ax.legend(frameon=False)
ax.set_title('Erosion profile vs target material',fontweight='bold',loc='left'); save(f,'21_material_erosion_profiles')
# 22 coil study V(t) + erosion
COIL=[('C1 +3000 / C2 −1450 (operating)','25us_v31_c2m1450_shield_z96_r8k','#111827'),('C2 −1200',P+'coil_c2m1200','#16a34a'),('C2 −2100',P+'coil_c2m2100','#dc2626'),('C1 +2000 / C2 −967 (⅔ strength)',P+'coil_c1p2000','#7c3aed')]
f=plt.figure(figsize=(11,7.6)); gs=f.add_gridspec(2,2,hspace=0.32); ax=[f.add_subplot(gs[0,0]),f.add_subplot(gs[0,1]),f.add_subplot(gs[1,:])]; crow=[]
for n,run,c in COIL:
    d=L(run); ax[0].plot(d['t_us'],d['V_target'],c=c,lw=1.2,label=n); ax[1].plot(d['t_us'],d['I_filt_mA'],c=c,lw=1.2)
    e=E(run); r=0.5*(e['r_edges_m'][1:]+e['r_edges_m'][:-1])*1e3; ax[2].plot(r,e['ions']/e['ions'].max(),c=c,lw=1.5)
    crow.append((n,)+ss(d))
ax[0].set(xlabel='time (µs)',ylabel='target voltage (V)',xlim=(0,25),ylim=(150,620)); ax[1].set(xlabel='time (µs)',ylabel='discharge current (mA)',xlim=(0,25),ylim=(0,60))
ax[2].set(xlabel='radius r (mm)',ylabel='ion flux to target (normalised)',xlim=(0,60)); ax[0].legend(frameon=False,fontsize=8.5)
f.suptitle('Coil study: discharge and erosion for four coil settings (Cu target, 8 kΩ)',fontweight='bold',x=0.01,ha='left'); save(f,'22_coil_study')
# 23 numerical checks
f=plt.figure(figsize=(11,7.6)); gs=f.add_gridspec(2,2,hspace=0.35); ax=[f.add_subplot(gs[0,0]),f.add_subplot(gs[0,1]),f.add_subplot(gs[1,:])]
a=L('10us_v31_c2m1450_shield'); b=L('25us_v31_c2m1450_shield_z96_r8k')
ax[0].plot(b['t_us'],b['V_target'],c='#111827',lw=1.2,label='domain 96 mm'); ax[0].plot(a['t_us'],a['V_target'],c='#f59e0b',lw=1.2,ls='--',label='domain 61 mm')
ax[0].set(xlabel='time (µs)',ylabel='target voltage (V)',xlim=(0,12),ylim=(150,620),title='Domain height (8 kΩ)'); ax[0].legend(frameon=False)
dx=L('10us_v31_c2m1450_shield_dx02'); c4=L(P+'z96_r4k'); f4=L(P+'z96_r4k_fine')
ax[1].plot(a['t_us'],a['V_target'],c='#111827',lw=1.2,label='8 kΩ, dx 0.4 mm'); ax[1].plot(dx['t_us'],dx['V_target'],c='#f59e0b',lw=1.2,ls='--',label='8 kΩ, dx 0.2 mm')
ax[1].plot(c4['t_us'],c4['V_target'],c='#2563eb',lw=1.2,label='4 kΩ, dx 0.4 mm'); ax[1].plot(f4['t_us'],f4['V_target'],c='#dc2626',lw=1.2,ls='--',label='4 kΩ, dx 0.2 mm (running)')
ax[1].axvline(9.0,c='#dc2626',lw=0.8,ls=':'); ax[1].text(9.15,330,'restart\n(9.0 µs)',fontsize=7.5,color='#dc2626')
ax[1].set(xlabel='time (µs)',ylabel='target voltage (V)',xlim=(0,12),ylim=(150,620),title='Grid convergence'); ax[1].legend(frameon=False,fontsize=8,loc='upper right')
r2=L(P+'z96_r2k'); ax[2].plot(r2['t_us'],np.abs(r2['I_filt_mA']),c='#dc2626',lw=1.2,label='2 kΩ, dx 0.4 mm |I|'); ax[2].plot(c4['t_us'],c4['I_filt_mA'],c='#2563eb',lw=1.2,label='4 kΩ, dx 0.4 mm')
ax[2].set_yscale('log'); ax[2].set(xlabel='time (µs)',ylabel='discharge current (mA)',xlim=(0,12),ylim=(0.1,3000),title='2 kΩ coarse grid: numerical blow-up'); ax[2].legend(frameon=False,fontsize=8)
f.suptitle('Numerical checks',fontweight='bold',x=0.01,ha='left'); save(f,'23_numerical_checks')
# 24 load line
f,ax=plt.subplots(figsize=(6.5,4))
pts=[('8 kΩ',L('25us_v31_c2m1450_shield_z96_r8k'),8000,'#111827',(18,20)),('4 kΩ',c4,4000,'#2563eb',(25,27.7))]
II=np.linspace(0,160,10)
for n,d,R,c,w in pts:
    V,sV,I,sI=ss(d,*w); ax.plot(II,600-II*1e-3*R,c=c,lw=0.8,ls='--'); ax.errorbar(I,V,xerr=sI,yerr=sV,fmt='o',c=c,ms=8,capsize=3); ax.annotate(f'{n}: {V:.0f} V, {I:.0f} mA',(I,V),xytext=(8,8),textcoords='offset points',color=c,fontweight='bold')
    ax.plot(d['I_filt_mA'],d['V_target'],c=c,lw=0.6,alpha=0.35)
ax.set(xlabel='discharge current (mA)',ylabel='target voltage (V)',xlim=(0,150),ylim=(100,620)); ax.set_title('Operating points on the ballast load lines (Cu)',fontweight='bold',loc='left')
ax.text(3,110,'dashed: V = 600 V − I·R;  faint: trajectory from ignition',fontsize=8,color='#4b5563'); save(f,'24_load_lines')
import json; json.dump({'mat':rows,'coil':crow},open(OUT+'table.json','w'),indent=1)
print(rows); print(crow)
