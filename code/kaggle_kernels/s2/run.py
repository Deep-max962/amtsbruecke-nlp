import glob, subprocess, sys
p = sorted(glob.glob('/kaggle/input/**/experiments/s2_fusion_rerank.py', recursive=True))[0]
print('running', p, flush=True)
subprocess.run([sys.executable, p], check=True)
