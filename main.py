import subprocess,sys
for module in ['src.eda','src.train','src.score']:
 subprocess.run([sys.executable,'-m',module],check=True)
