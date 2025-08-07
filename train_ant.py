import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback
from gymnasium.wrappers import RecordVideo
import os
import time
import pandas as pd
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor



# saute vite pour mettre fin a l'episode avec peu de pénalités
# saute vite pour teomber vite  = fin episode
class MotivatedAntWrapper(gym.Wrapper):
    """Wrapper renforcé pour encourager le mouvement réel"""

    def __init__(self, env):
        super().__init__(env)
        self.prev_x_pos = 0
        self.no_move_counter = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_x_pos = self.env.unwrapped.data.qpos[0]
        self.no_move_counter = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        current_x_pos = self.env.unwrapped.data.qpos[0]
        height = self.env.unwrapped.data.qpos[2]

        forward_velocity = current_x_pos - self.prev_x_pos
        moved = abs(forward_velocity) > 0.01

        survival_reward = 0.2
        forward_reward = forward_velocity * 10.0
        ctrl_cost = np.sum(np.square(action)) * 0.05
        stability_reward = 1.0 if height > 0.3 else -3.0
        distance_bonus = max(0, current_x_pos) * 0.1 if moved else 0.0

        if not moved:
            self.no_move_counter += 1
        else:
            self.no_move_counter = 0

        stagnation_penalty = -0.5 if self.no_move_counter > 50 else 0.0

        if height < 0.2:
            terminated = True
            stability_reward -= 5.0

        custom_reward = survival_reward + forward_reward + stability_reward + distance_bonus - ctrl_cost + stagnation_penalty

        self.prev_x_pos = current_x_pos
        return obs, custom_reward, terminated, truncated, info


def make_env():
    env = gym.make('Ant-v5')
    env = Monitor(env)  # Ajout ici
    env = MotivatedAntWrapper(env)
    return env


def evaluate_agent(model, eval_env, n_episodes=5):
    rewards = []
    for ep in range(n_episodes):
        obs = eval_env.reset()
        done = False
        ep_reward = 0
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            ep_reward += reward[0]
            if done:
                break
        rewards.append(ep_reward)
    return sum(rewards) / len(rewards)


def record_video(model, video_path, normalize_path=None):
    env = gym.make('Ant-v5', render_mode='rgb_array')
    env = MotivatedAntWrapper(env)
    env = RecordVideo(env, video_folder=video_path, episode_trigger=lambda x: True)
    env = DummyVecEnv([lambda: env])

    if normalize_path:
        env = VecNormalize.load(normalize_path, env)
        env.training = False
        env.norm_reward = False

    obs = env.reset()
    done = False
    steps = 0

    while not done and steps < 1000:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        steps += 1

    env.close()


def train():
    env = DummyVecEnv([make_env])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=32,
        n_epochs=5,
        gamma=0.995,
        gae_lambda=0.9,
        clip_range=0.1,
        ent_coef=0.005,
        vf_coef=0.5,
        policy_kwargs=dict(
            net_arch=[128, 128],
            activation_fn=torch.nn.Tanh
        )
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='models/',
        log_path='logs/',
        eval_freq=10000,
        deterministic=True,
        render=False
    )

    rewards_log = []
    total_steps = 200_000
    save_every = 10_000

    print("\n🚀 Entraînement de l'agent motivé")
    for step in range(0, total_steps + 1, save_every):
        print(f"\n🔁 Training: {step} ➔ {step + save_every}")
        model.learn(
            total_timesteps=save_every,
            reset_num_timesteps=False,
            callback=eval_callback
        )

        model_path = f"models/ppo_ant_step_{step + save_every}"
        norm_path = f"models/vec_normalize_step_{step + save_every}.pkl"

        model.save(model_path)
        env.save(norm_path)

        video_dir = f"videos/step_{step + save_every}"
        os.makedirs(video_dir, exist_ok=True)
        record_video(model, video_dir, normalize_path=norm_path)

        mean_reward = evaluate_agent(model, eval_env)
        rewards_log.append({'steps': step + save_every, 'mean_reward': mean_reward})
        print(f"✅ Step {step + save_every} - Mean Reward: {mean_reward:.2f}")

    df = pd.DataFrame(rewards_log)
    df.to_csv("training_rewards.csv", index=False)
    print("\n📊 Historique des rewards enregistré dans training_rewards.csv")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

    train()
