"""Leading forward FLOPs for the exact native Qwen/Ridge timing prompts. CPU arithmetic only."""
import json
import math
from pathlib import Path

from qwen_flops import CONV,H,K,V,fwd

WIDTH=64
HIDDEN=1024
ROLE=8
WINDOW=16
PROJECTIONS=[(6144,1024),(2048,1024),(16,1024),(16,1024),(1024,2048)]


def mixer(length,decode):
    dense=2*sum(a*b+4*(a+b) for a,b in PROJECTIONS)*length
    conv=CONV*(2*length if decode else length+3)
    tile=6*64*K*V+4*64**2*(K+V)+20*16**2*K+32*16**3
    scan=H*7*K*V*length if decode else H*math.ceil(length/64)*tile
    return dense+conv+scan


def ridge_extra(t):
    d=WIDTH
    # Static projection in/out, three learned roles and a scalar write gate.
    dense=t*(4*HIDDEN*d+2*HIDDEN*(3*ROLE+1)+2*3*WINDOW*(ROLE+d))
    scan=0
    for lo in range(0,t,32):
        b=min(32,t-lo)
        # Count each GEMM with two ops/MAC, including both causal lookups.
        scan+=14*b*d*d + 18*b*b*d
        if b>1:scan+=b*b*d+b**3/3
    return dense+scan


def summarize(timings):
    result={'sha':timings['sha'],'checkpoint':timings['checkpoints'],'timings':timings['summary'],
            'prompt_lengths':sorted({r['length'] for r in timings['rows']}),'quiet_checks':timings['quiet'],'flops':{}}
    for phase in ('prefill','decode'):
        full=selected=extra=0
        dec=phase=='decode'
        for context in result['prompt_lengths']:
            length=1 if dec else context
            full+=fwd('all_lora',length,1,decode_context=context if dec else None)
            selected+=2*mixer(length,dec)
            extra+=2*ridge_extra(length)
        result['flops'][phase]={'standard_whole':full,'standard_selected':selected,'ridge_extra':extra,
                                'whole_ratio':(full+extra)/full,'selected_ratio':(selected+extra)/selected}
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())),ensure_ascii=False,indent=1))
