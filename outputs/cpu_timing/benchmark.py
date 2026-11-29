import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import sys,time,json,platform
from pathlib import Path
from argparse import Namespace
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_compilation_cache_dir','/tmp/ches_cpu_timing_cache')
import run,agent as A,env as E
from data import CFG,make_world,make_trace
args=Namespace(width=64,history=4,batch=256,gamma=.9,ent_ratio=.1,plain_critic=False,envs=8,chunk=50,updates=8,learn_start=40,buffer=32000,seeds=[0,1,2])
world=make_world();configs=run.configs_of(args);C=len(configs)
print(f'CPU benchmark: {C} agents, 8 envs, width64, batch256, replay32000; 50-step segment + 8 updates.',flush=True)
print('The segment resets environments; it measures steady compute throughput, not learning quality.',flush=True)
fn=run.build(world,50,args)
caps,pids=run.caps_pids(world,configs);caps=jnp.array(caps);pids=jnp.array(pids)
init_keys=jnp.stack([jax.random.fold_in(jax.random.PRNGKey(1000+s),i) for i,(_,_,s) in enumerate(configs)])
agents=jax.vmap(lambda k:A.init_agent(k,E.F,fn['hp']))(init_keys)
agents=jax.tree.map(lambda x:jnp.array(np.asarray(x)),agents)
buffers=jax.vmap(lambda _:A.init_buffer(8,4000,20,E.F,21))(jnp.arange(C))
keys=jax.random.split(jax.random.PRNGKey(0),C+1)[1:]
trs=[make_trace(world,'train',i) for i in range(8)]
traces={k:jnp.asarray(np.stack([t[k][:50] for t in trs]).astype(np.float32 if trs[0][k].dtype==np.float64 else np.int32)) for k in trs[0]}
jax.block_until_ready((agents,buffers,keys,traces))
print('Initialized; starting first compiled training segment.',flush=True)
times=[]
for i in range(3):
 start=time.perf_counter()
 agents,buffers,keys,metrics=fn['iteration'](agents,buffers,jnp.int32(i*50),keys,jnp.int32(i),caps,pids,traces)
 jax.block_until_ready((agents,buffers,keys,metrics))
 elapsed=time.perf_counter()-start;times.append(elapsed)
 critic=float(np.asarray(metrics['critic_loss']).mean())
 print(f'Segment {i+1}: {elapsed:.3f} s; mean critic_loss={critic:.4f}',flush=True)
 report=dict(device=str(jax.devices()),jax=jax.__version__,agents=C,envs=8,batch=256,width=64,buffer=32000,segment_env_steps=50,updates_per_segment=8,learn_start_for_benchmark=40,segments_seconds=times,notes='Full-shaped 36-agent training segment; environments reset each 50 steps. Extrapolation excludes initial compilation, validation, evaluation and plotting.')
 if len(times)>1:
  report['steady_segment_seconds']=float(np.median(times[1:]));report['extrapolated_training_hours']=report['steady_segment_seconds']*40*100/3600
 Path('outputs/cpu_timing/timing.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
