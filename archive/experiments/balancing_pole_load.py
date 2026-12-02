from stable_baselines3 import SAC
import gym

# Define the directory for the saved model
DIR = "sac_pendulum_checkpoint.zip"

# Load the environment
env = gym.make("Pendulum-v1", render_mode="human")

# Load the trained model
model = SAC.load(DIR, env=env)

# Test the trained model
obs, _ = env.reset()  # Reset the environment
for _ in range(1000):  # Run for 1000 steps
    # Predict the action
    action, _states = model.predict(obs, deterministic=True)

    # Step the environment
    obs, reward, terminated, truncated, info = env.step(action)

    # Combine terminated and truncated to check if the episode has ended
    done = terminated or truncated

    if done:
        obs, _ = env.reset()
