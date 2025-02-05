import subprocess
import json

with open("config.json") as config_file:
    config = json.load(config_file)

algorithm = config.get("algorithm", "splatfacto")

# Run command based on selected algorithm
command = ["ns-train", algorithm, "--data", ".", "--pipeline.model.camera-optimizer.mode=SO3xR3"]

# Run the convertor script
subprocess.run(["python", "convertor.py"], check=True)

# Execute the command
subprocess.run(command, check=True)
