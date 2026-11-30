"""0.10_C language-model and mixer FLOP estimates at B=8,T=1024 under the common 0.8_J convention."""
import numpy as np

T, B, W, H, K, F, V = 1024,8,768,6,128,2048,32000
PROJ = 2*(5*W*W+2*W*H) + 2*3*4*W
KDA_PROJ_DELTA = 2*(W*128+128*H*K-W*H)
MLP = 6*W*F
ATTN = 8*W*W + 2*W*(T+1)
HEAD = 2*W*V

def cost(n,kda,train):
    dense_multiplier=3 if train else 1
    scan=(22 if train else 7)*H*K*K
    gdn=dense_multiplier*PROJ+scan
    mlp=dense_multiplier*MLP
    base=9*gdn+3*dense_multiplier*ATTN+12*mlp+dense_multiplier*HEAD
    delta=dense_multiplier*KDA_PROJ_DELTA if kda else 0
    candidate=base+9*delta+2*(n-1)*scan
    target=gdn+delta+(n-1)*scan
    return (candidate*T*B/1e12,candidate/base,target/gdn,(mlp+target)/(mlp+gdn))

def draws(steps):
    seeds=[]
    for seed in (0,1):
        ns=[int(np.random.default_rng([seed,i,0x686F7073]).choice([2,4,8])) for i in range(1,steps+1)]
        seeds.append(ns)
    return seeds

if __name__=="__main__":
    for steps in (429,2288):
        ns=draws(steps)
        print("steps",steps,"draws 2/4/8",[[x.count(n) for n in (2,4,8)] for x in ns])
        print("training TF, LM, mixer, block",cost(np.mean(ns),True,True))
    for phase in (False,True):
        for n in (1,2,4,8,14/3):
            print("training" if phase else "forward",n,cost(n,True,phase))
        print("GDN",cost(1,False,phase))
