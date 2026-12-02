import gym

# Load the environment with the render_mode specified
env = gym.make("Pendulum-v1", render_mode="human")  # "human" mode for visualization

# Reset the environment
obs, _ = env.reset()

for _ in range(100):  # Run for 100 steps
    # Take a random action
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    # Combine terminated and truncated to check if the episode has ended
    done = terminated or truncated

    if done:
        obs, _ = env.reset()  # Reset the environment when the episode ends
