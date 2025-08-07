import gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

def run():
    # Charger l’environnement
    env = gymnasium.make('Ant-v5')
    env = DummyVecEnv([lambda: env])

    # Charger le modèle entraîné
    model = PPO.load("./models/phase3_normalize")

    # Lancer la simulation
    obs = env.reset()
    for _ in range(2000):
        action, _ = model.predict(obs)
        obs, reward, done, info = env.step(action)
        env.render()

    env.close()

if __name__ == "__main__":
    run()
