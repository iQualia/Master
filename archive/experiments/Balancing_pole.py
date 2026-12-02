import gym
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env

# Load and wrap the environment in a DummyVecEnv
env = make_vec_env("Pendulum-v1", n_envs=1)

# Initialize the SAC model
model = SAC("MlpPolicy", env, verbose=1)

# Train the model
model.learn(total_timesteps=10000)
model.save("sac_pendulum_checkpoint")

# Test the trained model
obs = env.reset()
for _ in range(1000):
    # `obs` is already a NumPy array with `VecEnv`
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    env.render()
