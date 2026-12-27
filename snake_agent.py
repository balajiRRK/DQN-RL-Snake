import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import pygame
from game_environment import SnakeEnv
import imageio
import matplotlib.pyplot as plt
import time
import os
import shutil

# Hyperparameters
GAMMA = 0.99
LR = 2.5e-4
BATCH_SIZE = 64
TRAIN_EVERY = 4 # one gradient update per 4 env
MEMORY_SIZE = 50000
EPSILON_START = 1.0
EPSILON_DECAY = 0.9995
EPSILON_END = 0.01
TARGET_UPDATE_STEPS = 250
EPISODES = 20000

# Replay settings
USE_PER = True            # False = plain uniform replay, True = prioritized experience replay
MIN_REPLAY = 1000         # don't start training until the buffer has this many samples
PER_ALPHA = 0.6           # how strongly to prioritize surprising transitions
PER_BETA_START = 0.4      # importance-sampling correction at the start...
PER_BETA_STEPS = 125_000  # ...rising linearly to 1.0 over this many training steps
PER_EPS = 1e-3            # keeps every priority above zero

LOG_INTERVAL = 100
RENDER_EVERY = 50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

def save_video(filename, frames, fps=15):
    if not frames:
        print(f"Skipping {filename}: no frames captured.")
        return
    try:
        imageio.mimwrite(filename, frames, fps=fps, codec="libx264", quality=8)
        print(f"Saved {filename} ({len(frames)} frames).")
    except Exception as exc:
        print(f"Could not save {filename}: {exc}")
        print("Install the MP4 backend with: py -3.12 -m pip install imageio-ffmpeg")

# CNN
class DQN(nn.Module):
    def __init__(self, grid_h, grid_w, n_actions):
        super().__init__()

        obs_shape = (3, 2*grid_h - 1, 2*grid_w - 1)
        
        # Our observation is now 3 channels (body, food, wall).
        # So Conv2d must expect in_channels=3.
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(), # 39 -> 20
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(), # 20 -> 10
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        ) 
        
        with torch.no_grad():
            conv_output_size = self.conv(torch.zeros(1, *obs_shape)).flatten(1).shape[1]

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_output_size, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions) # One Q-value per action
        )

    def forward(self, x):
        # Expect x of shape (batch, 3, 39, 39)
        x = self.conv(x)   # -> (batch, 64, 10, 10)
        return self.fc(x)  # -> (batch, n_actions)

class UniformReplay:
    def __init__(self, capacity, obs_shape):
        self.capacity = capacity
        self.obs      = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions  = np.zeros(capacity, dtype=np.int64)
        self.rewards  = np.zeros(capacity, dtype=np.float32)
        self.dones    = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, transition):
        obs, action, reward, next_obs, done = transition
        i = self.pos
        self.obs[i]      = np.round(obs * 255).astype(np.uint8)
        self.next_obs[i] = np.round(next_obs * 255).astype(np.uint8)
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _gather(self, idx):
        return (self.obs[idx].astype(np.float32) / 255.0,
                self.actions[idx],
                self.rewards[idx],
                self.next_obs[idx].astype(np.float32) / 255.0,
                self.dones[idx])

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        weights = np.ones(batch_size, dtype=np.float32)   # uniform: every weight is 1
        return (*self._gather(idx), idx, weights)

    def update_priorities(self, idx, td_errors):
        pass   # uniform replay has no priorities

    def __len__(self):
        return self.size


class PrioritizedReplay(UniformReplay):
    # Proportional PER with importance-sampling weights (Schaul et al., 2016)
    def __init__(self, capacity, obs_shape, alpha=0.6, beta_start=0.4,
                 beta_steps=500_000, eps=1e-3):
        super().__init__(capacity, obs_shape)
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_priority = 1.0
        self.sample_calls = 0

    def push(self, transition):
        i = self.pos
        super().push(transition)
        # new transitions get the highest priority so each is replayed at least once
        self.priorities[i] = self.max_priority

    def sample(self, batch_size):
        prios = self.priorities[:self.size]
        probs = prios / prios.sum()
        idx = np.random.choice(self.size, size=batch_size, p=probs)

        # beta rises from beta_start to 1.0
        frac = min(1.0, self.sample_calls / self.beta_steps)
        beta = self.beta_start + (1.0 - self.beta_start) * frac
        self.sample_calls += 1

        # importance-sampling weights: w = (N * P(i)) ** -beta, scaled so max is 1
        weights = (self.size * probs[idx]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)
        return (*self._gather(idx), idx, weights)

    def update_priorities(self, idx, td_errors):
        new_p = (np.abs(td_errors) + self.eps) ** self.alpha
        self.priorities[idx] = new_p
        self.max_priority = max(self.max_priority, float(new_p.max()))

def check_window_events():
    # services the OS message queue (prevents "Not Responding") and lets the X button stop training
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            raise KeyboardInterrupt

def rolling_mean(values, window):
    # trailing rolling mean that ignores NaNs (NaN = "no update happened that episode")
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(len(arr), np.nan)
    for i in range(window - 1, len(arr)):
        w = arr[i - window + 1:i + 1]
        if not np.all(np.isnan(w)):
            out[i] = np.nanmean(w)
    return out

def train(model_path=None):

    start_time = time.time()

    epsilon_decay = EPSILON_DECAY

    env = SnakeEnv()
    grid_h, grid_w = env.grid_height, env.grid_width
    n_actions = 3  # turn left, straight, turn right

    policy_net = DQN(grid_h, grid_w, n_actions).to(device)
    target_net = DQN(grid_h, grid_w, n_actions).to(device)

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    obs_shape = (3, 2*grid_h - 1, 2*grid_w - 1)
    if USE_PER:
        memory = PrioritizedReplay(MEMORY_SIZE, obs_shape, alpha=PER_ALPHA,
                                beta_start=PER_BETA_START,
                                beta_steps=PER_BETA_STEPS, eps=PER_EPS)
    else:
        memory = UniformReplay(MEMORY_SIZE, obs_shape)

    best_rendered_score = -float("inf")
    best_score = -float("inf")
    video_filename = "best_snake_episode.mp4"
    model_save_path = "best_model.pth"
    checkpoint_save_path = "training_checkpoint.pth"

    all_scores = []
    all_losses = []
    global_step = 0 # counts gradient updates, used for target-network sync
    env_steps = 0
    last_log_time = time.time()
    last_log_steps = 0
    render_time = 0.0

    if model_path is not None:
        print(f"Loading model from file: {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False) # Don't run with untrusted files

        if isinstance(checkpoint, dict) and "policy_net_state" in checkpoint:
            print(f"Model weights and additional training details found from file: {model_path}")
            policy_net.load_state_dict(checkpoint["policy_net_state"])
            target_net.load_state_dict(checkpoint["target_net_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            for g in optimizer.param_groups:
                g["lr"] = LR
            epsilon = 0.2
            epsilon_decay = 0.998
            
            all_scores = checkpoint.get("scores", [])
            all_losses = checkpoint.get("losses", [])
            resume_training_points = checkpoint.get("resume_training_points", [0])
            start_episode = len(all_scores)

            resume_training_points.append(start_episode)

            global_step = checkpoint.get("global_step", 0)
            if USE_PER:
                memory.sample_calls = checkpoint.get("per_sample_calls", 0)
        else:
            print(f"Only model weights found from file: {model_path}")
            policy_net.load_state_dict(checkpoint)
            target_net.load_state_dict(checkpoint)
            optimizer = optim.Adam(policy_net.parameters(), lr=LR)
            all_scores, all_losses = [], []
            resume_training_points = [0]
            start_episode = 0
            epsilon = 0.2
            epsilon_decay = 0.998
    else:
        start_episode = 0
        resume_training_points = [0]
        epsilon = EPSILON_START

    try: 
        for episode in range(start_episode, EPISODES + start_episode):
            obs = env.reset()
            total_reward = 0
            steps_since_last_fruit = 0
            done = False

            render = episode % RENDER_EVERY == 0
            frames = []
            episode_losses = []

            while not done:
                check_window_events()

                if render:
                    tO = time.time()
                    pygame.event.pump()
                    env.window.fill("black")
                    env.draw_snake()
                    env.draw_food()
                    env.display_score()
                    pygame.display.flip()
                    env.clock.tick(30)

                    frame = pygame.surfarray.array3d(env.window)
                    frame = frame.transpose([1, 0, 2]) # transpose (Width, Height, Channel) to (Height, Width, Channel)
                    frames.append(frame) 

                    render_time += time.time() - tO

                # choose between random action and policy net action
                if random.random() < epsilon:
                    action = random.randint(0, n_actions - 1)
                else:
                    with torch.no_grad():
                        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        action = policy_net(obs_tensor).argmax().item()
                
                # Step through environment
                next_obs, reward, done = env.step(action)

                # cycle detection:
                if reward > 0: 
                    steps_since_last_fruit = 0
                else:
                    steps_since_last_fruit += 1
                
                # update reward before ending episode
                if steps_since_last_fruit > 100 * len(env.snake_body) and not done:
                    print(f"Episode {episode} ended due to snake not eating fruit for {steps_since_last_fruit} steps.")
                    reward = -1.0
                    done = True
                
                memory.push((obs, action, reward, next_obs, done))
                obs = next_obs
                total_reward += reward
                env_steps += 1

                # Train the network
                if len(memory) >= MIN_REPLAY and env_steps % TRAIN_EVERY == 0:
                    (obs_np, act_np, rew_np, next_obs_np,
                    done_np, idx, w_np) = memory.sample(BATCH_SIZE)

                    obs_batch      = torch.from_numpy(obs_np).to(device)
                    action_batch   = torch.from_numpy(act_np).unsqueeze(1).to(device)
                    reward_batch   = torch.from_numpy(rew_np).unsqueeze(1).to(device)
                    next_obs_batch = torch.from_numpy(next_obs_np).to(device)
                    done_batch     = torch.from_numpy(done_np).unsqueeze(1).to(device)
                    weights        = torch.from_numpy(w_np).unsqueeze(1).to(device)

                    #1 Forward pass
                    q_values = policy_net(obs_batch).gather(1, action_batch)
                    with torch.no_grad():
                        # Double DQN: pick the action with policy_net, evaluate it with target_net
                        best_next_actions = policy_net(next_obs_batch).argmax(1).unsqueeze(1)
                        target_q_values = target_net(next_obs_batch).gather(1, best_next_actions)
                        target_q = reward_batch + GAMMA * target_q_values * (1 - done_batch)

                    #2 Loss: Huber loss (smooth L1) with importance-sampling weights
                    per_sample_loss = nn.functional.smooth_l1_loss(q_values, target_q, reduction="none")
                    loss = (weights * per_sample_loss).mean()

                    #3 Optimizer zero grad zeros out gradients since gradients can accumulate into next iteration even though they have already been applied 
                    optimizer.zero_grad()

                    #4 Backprop
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)

                    #5 Gradient Descent
                    optimizer.step()

                    # sync target network by step count
                    global_step += 1
                    if global_step % TARGET_UPDATE_STEPS == 0:
                        target_net.load_state_dict(policy_net.state_dict())

                    # Tell the buffer how surprised the network was (no-op for uniform replay)
                    td_errors = (target_q - q_values).detach().abs().squeeze(1).cpu().numpy()
                    memory.update_priorities(idx, td_errors)

                    # visualization
                    episode_losses.append(loss.item())
                
            score = env.snake_size - env.STARTING_SIZE

            # visualization
            avg_loss = np.mean(episode_losses) if episode_losses else float("nan")
            all_losses.append(avg_loss)
            all_scores.append(score)

            epsilon = max(EPSILON_END, epsilon * epsilon_decay)

            print(f"Episode {episode}, Total reward: {round(total_reward, 2)}, Score: {score}, Epsilon: {epsilon:.3f}")

            if episode % LOG_INTERVAL == 0 and episode != 0:
                recent_scores = all_scores[-LOG_INTERVAL:] if len(all_scores) >= LOG_INTERVAL else all_scores
                avg_recent_score = np.mean(recent_scores)
                print(f"Average score from episodes {episode - LOG_INTERVAL}-{episode}: {avg_recent_score:.2f}")

                now = time.time()
                sps = (env_steps - last_log_steps) / (now - last_log_time - render_time)
                last_log_time, last_log_steps, render_time = now, env_steps, 0.0
                print(f"Env steps/s: {sps:.0f}")

            # NOTE: only saves best score episode AMONG the few ones recorded...
            if render and score > best_rendered_score:
                best_rendered_score = score
                print(f"New best video score {best_rendered_score} at episode {episode}. Saving video...")
                tO = time.time()
                save_video(video_filename, frames)
                render_time += time.time() - tO

            if score > best_score: # best total score among all episodes
                best_score = score
                print(f"New best overall score: {best_score}")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user\n")
    finally:
        torch.save(policy_net.state_dict(), model_save_path) # save just the model for testing purposes
        torch.save({
            "policy_net_state": policy_net.state_dict(),
            "target_net_state": target_net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scores": all_scores,
            "losses": all_losses,
            "resume_training_points": resume_training_points,
            "global_step": global_step,
            "per_sample_calls": getattr(memory, "sample_calls", 0),

        }, checkpoint_save_path) # save model and other info to continue training

        # After training complete:
        if not all_scores:
            print("No completed episodes, skipping plots.")
            return
        window = max(1, min(50, len(all_scores)))

        episodes = np.arange(len(all_scores))
        rolling_scores = np.convolve(all_scores, np.ones(window)/window, mode='valid')
        rolling_losses = rolling_mean(all_losses, window)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        ax1.plot(episodes[len(episodes) - len(rolling_scores):], rolling_scores, label=f"Avg Score ({window}-episode window)")

        ax1.set_title("Smoothed Score per Episode")
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Score")
        ax1.grid(True)

        ax2.plot(episodes[len(episodes) - len(rolling_losses):], rolling_losses, label=f"Avg Loss ({window}-episode window)", color="orange")

        # after you plot curves on ax1 and ax2:
        if len(resume_training_points) > 1:
            # label just the first resume line so the legend isn't spammy
            first = True
            for i, ep in enumerate(resume_training_points[1:], start=1):  # skip the initial 0
                label = "Continued Training Start" if first else None
                ax1.axvline(x=ep, color='red', linestyle='--', linewidth=2, label=label)
                ax2.axvline(x=ep, color='red', linestyle='--', linewidth=2, label=label if first else None)
                first = False

                # Optional: add tiny vertical labels near the top of the axes (axis-relative y=0.95)
                ax1.text(ep, 0.95, f"Resume #{i}", rotation=90, va='top', ha='right',
                        color='red', transform=ax1.get_xaxis_transform())
                ax2.text(ep, 0.95, f"Resume #{i}", rotation=90, va='top', ha='right',
                        color='red', transform=ax2.get_xaxis_transform())


        ax2.set_title("Smoothed Loss per Episode")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Loss")
        ax2.grid(True)

        elapsed = time.time() - start_time
        minutes, seconds = divmod(int(elapsed), 60)
        
        training_info = f"Training Time: {minutes}m {seconds}s | Episodes: {len(all_scores) - start_episode} | Best Score: {best_score} | Epsilon Decay: {epsilon_decay}"
        fig.suptitle(f"Snake AI Training Results - {training_info}", fontsize=12, y=0.98)   

        ax1.legend()
        ax2.legend()

        plt.tight_layout()
        plt.savefig("training_metrics.png")

        print(f"\nTotal training time: {minutes} minutes and {seconds} seconds")

        print(f"\nBest score from a single episode in training: {best_score}")

def grab_frame(env):
    env.window.fill('black')
    env.draw_snake()
    env.draw_food()
    env.display_score()
    return pygame.surfarray.array3d(env.window).transpose([1, 0, 2])  # (W,H,C) -> (H,W,C)

def test(model_path, episodes=500, video_fps=15, max_steps=50000):
    start_time = time.time()

    env = SnakeEnv(headless=True)
    grid_h, grid_w = env.grid_height, env.grid_width
    n_actions = 3

    policy_net = DQN(grid_h, grid_w, n_actions).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device))
    policy_net.eval()

    video_filename = 'best_snake_episode.mp4'
    best_score = -float("inf")
    all_scores = []
    total_steps = 0
    last_log_time = time.time()
    last_log_steps = 0
    tmp_file = None

    try:
        for episode in range(episodes):
            obs = env.reset()
            total_reward = 0
            done = False
            steps = 0
            steps_since_fruit = 0
            last_size = env.snake_size
            timed_out = False

            tmp_file = f"_tmp_episode_{episode}.mp4"
            writer = imageio.get_writer(tmp_file, fps=video_fps, codec="libx264", quality=8)

            try:
                while not done and steps < max_steps:
                    writer.append_data(grab_frame(env))   # stream frame to disk, nothing kept in RAM

                    # Choose best action without exploration
                    with torch.no_grad():
                        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        action = policy_net(obs_tensor).argmax().item()

                    obs, reward, done = env.step(action)
                    total_reward += reward
                    steps += 1
                    total_steps += 1

                    # same loop/timeout rule as training
                    if env.snake_size > last_size:
                        last_size = env.snake_size
                        steps_since_fruit = 0
                    else:
                        steps_since_fruit += 1
                    if not done and steps_since_fruit > 100 * len(env.snake_body):
                        timed_out = True
                        done = True

                if not done:             # stopped by max_steps safety cap
                    timed_out = True
                writer.append_data(grab_frame(env))   # final frame
            finally:
                writer.close()

            score = env.snake_size - env.STARTING_SIZE
            all_scores.append(score)

            print(f"Episode {episode}, Steps: {steps}, Total reward: {round(total_reward, 2)}, Score: {score}"
                  + (" (timed out)" if timed_out else ""))

            if episode % LOG_INTERVAL == 0 and episode != 0:
                recent_scores = all_scores[-LOG_INTERVAL:]
                print(f"Average score from episodes {episode - LOG_INTERVAL}-{episode}: {np.mean(recent_scores):.2f}")

                now = time.time()
                sps = (total_steps - last_log_steps) / (now - last_log_time)
                last_log_time, last_log_steps = now, total_steps
                print(f"Env steps/s: {sps:.0f}")

            if score > best_score:
                best_score = score
                print(f"New best overall score: {best_score}")
                shutil.move(tmp_file, video_filename)     # overwrites the previous best
                print(f"New best video score {best_score} at episode {episode}. Saved {video_filename}")
            else:
                os.remove(tmp_file)
            tmp_file = None

    except KeyboardInterrupt:
        print("\nTesting interrupted by user\n")
        if tmp_file and os.path.exists(tmp_file):
            os.remove(tmp_file)
    finally:
        elapsed = time.time() - start_time
        minutes, seconds = divmod(int(elapsed), 60)

        print(f"\nTotal testing time: {minutes} minutes and {seconds} seconds")
        if all_scores:
            print(f"\nBest score from a single episode in testing: {best_score}")
            print(f"Average score over {len(all_scores)} episodes: {np.mean(all_scores):.2f}")

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python script.py <train|test> <model_weights_filename>.pth")
        sys.exit(1)

    mode = sys.argv[1]
    model_path_arg = sys.argv[2] if len(sys.argv) > 2 else None

    try:
        if mode == "train":
            train(model_path_arg)
        elif mode == "test":
            if model_path_arg is None:
                print("Error: Please provide a model path for testing")
                sys.exit(1)
            test(model_path_arg)
        else:
            print("Error: Invalid mode, use either \"train\" or \"test\"")
    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
        pygame.quit()