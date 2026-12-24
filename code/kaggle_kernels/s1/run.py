import glob, subprocess, sys
p = sorted(glob.glob('/kaggle/input/**/experiments/s1_baselines.py', recursive=True))[0]
print('running', p, flush=True)
subprocess.run([sys.executable, p], check=True)
