import subprocess
import json
import os

# Load the configuration
with open('config.json') as f:
    config = json.load(f)

algorithm = config.get('algorithm', 'splatfacto')

# Run command based on selected algorithm
command = ['ns-train', algorithm, '--data', '.', '--pipeline.model.camera-optimizer.mode=SO3xR3', '--start-paused', 'True']

# Run the convertor script
subprocess.run(['python', 'convertor.py'], check=True)

# Execute the command
subprocess.run(command, check=True)
