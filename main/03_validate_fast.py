from dynamics_fast import simulate_metrics,estimate_period
p=dict(delta=0.0023697276,ks=0.2874794282,ki=1.6385720796,gamma=0.3087329320,A=0.84469079,Omega=0.0859360501)
for spp in (120,180,240,360,480):
    lle,meanx,minx,maxx,ps,px=simulate_metrics(**p,s0=.30,x0=.05,ntrans=80,nanal=120,spp=spp,wave=0,store=60)
    print(spp,lle,estimate_period(ps,px),meanx,minx,maxx)
