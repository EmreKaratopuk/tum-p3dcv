import subprocess

# Run the convertor script
subprocess.run(['python', 'convertor.py'], check=True)

# Begin training
subprocess.run(['ns-train', 'splatfacto', '--data', '.', '--pipeline.model.camera-optimizer.mode=SO3xR3', '--start-paused', 'True'], check=True)
