import copy
import glob
import re

import torch
import torch.optim as optim
import numpy as np
import os
from collections import deque

# Assuming the environment and MCTS components are in these files
from pettingzoo.classic import connect_four_v3
from Ben_MCTS import AlphaZeroNet, MCTSNode, mcts_search, ReplayBuffer, clone_env, prepare_state


def find_latest_model(save_dir="saved_models_az"):
    """
    Find the latest saved model in the save directory.
    Returns the path and episode number, or (None, 0) if no models found.
    """
    if not os.path.exists(save_dir):
        return None, 0

    model_files = glob.glob(os.path.join(save_dir, "alphazero_connect4_e*.pth"))
    if not model_files:
        return None, 0

    # Extract episode numbers and find the highest
    latest_episode = 0
    latest_path = None

    for file_path in model_files:
        filename = os.path.basename(file_path)
        match = re.search(r'alphazero_connect4_e(\d+)\.pth', filename)
        if match:
            episode_num = int(match.group(1))
            if episode_num > latest_episode:
                latest_episode = episode_num
                latest_path = file_path

    return latest_path, latest_episode


def train_alphazero(num_episodes=1000, num_simulations=100, buffer_size=20000, batch_size=64, learning_rate=1e-4,
                   training_epochs=5, games_per_iteration=10, resume_training=True,
                   epsilon_start=0.5, epsilon_end=0.05, epsilon_decay_moves=20):
    """
    Main training loop for the AlphaZero agent.

    Args:
        epsilon_start: Starting epsilon for random action selection (0.5 = 50% random)
        epsilon_end: Final epsilon (0.05 = 5% random)
        epsilon_decay_moves: Number of moves over which to decay epsilon
    """
    # --- Initialization ---
    env = connect_four_v3.env(render_mode=None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # The single, two-headed network with 3 input channels
    net = AlphaZeroNet(input_channels=3, num_actions=env.action_space('player_0').n).to(device)
    optimizer = optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-4)

    # --- Try to resume from latest checkpoint ---
    start_episode = 0
    if resume_training:
        latest_model_path, latest_episode = find_latest_model()
        if latest_model_path is not None:
            try:
                net.load_state_dict(torch.load(latest_model_path, map_location=device))
                start_episode = latest_episode
                print(f"✅ Resumed training from {latest_model_path}")
                print(f"   Starting from episode {start_episode + 1}")
            except Exception as e:
                print(f"❌ Failed to load model from {latest_model_path}: {e}")
                print("   Starting training from scratch")
        else:
            print("🆕 No existing models found. Starting training from scratch")
    else:
        print("🆕 Resume disabled. Starting training from scratch")

    # --- Loss Functions ---
    policy_loss_fn = torch.nn.CrossEntropyLoss()
    value_loss_fn = torch.nn.MSELoss()

    print(f"Starting AlphaZero training from episode {start_episode + 1}...")
    iteration = 0
    replay_buffer = ReplayBuffer(capacity=buffer_size)

    for episode in range(start_episode, start_episode + num_episodes):
        # --- Track iteration boundaries for logging ---
        if (episode - start_episode) % games_per_iteration == 0:
            iteration += 1
            print(f"\n=== Starting Iteration {iteration} ===")
            print(f"Episodes {episode + 1}-{min(episode + games_per_iteration, start_episode + num_episodes)}")

        # --- 1. Self-Play Phase ---
        net.eval()
        game_history = []
        env.reset()
        rewards = {}
        move_count = 0  # Track moves for epsilon decay

        for agent_id in env.agent_iter():
            observation, reward, terminated, truncated, info = env.last()
            done = terminated or truncated

            if done:
                rewards[agent_id] = reward
                env.step(None)
                continue

            player_idx = env.possible_agents.index(agent_id)

            # Calculate current epsilon based on move count
            if move_count < epsilon_decay_moves:
                # Linear decay from start to end epsilon
                progress = move_count / epsilon_decay_moves
                current_epsilon = epsilon_start * (1 - progress) + epsilon_end * progress
            else:
                # Use minimum epsilon after decay period
                current_epsilon = epsilon_end

            # Prepare the state with the player turn channel
            current_state_repr = prepare_state(observation['observation'], player_idx)

            root_node = MCTSNode(state=current_state_repr, env=clone_env(env))
            _, mcts_policy_probs = mcts_search(root_node, net, num_simulations)

            # Get valid actions from action mask
            action_mask = observation['action_mask']
            valid_actions = np.where(action_mask == 1)[0]

            # Apply epsilon-greedy to the MCTS policy probabilities
            if np.random.rand() < current_epsilon:
                # Exploration: sample from valid actions only
                action = np.random.choice(valid_actions)
            else:
                # Exploitation
                action = np.random.choice(len(mcts_policy_probs), p=mcts_policy_probs)

            # Store experience for training
            game_history.append((current_state_repr, mcts_policy_probs, agent_id))

            env.step(action)
            move_count += 1
        # --- Game Over: Assign Results and Store in Replay Buffer ---
        player_0_id, player_1_id = env.possible_agents[0], env.possible_agents[1]
        player_0_reward = rewards.get(player_0_id)

        for state, policy, agent_id in game_history:
            value = player_0_reward if agent_id == player_0_id else -player_0_reward
            replay_buffer.add(state, policy, value)

        # --- 2. Training Phase (at end of each iteration) ---
        if (episode + 1 - start_episode) % games_per_iteration == 0 or episode == start_episode + num_episodes - 1:
            if len(replay_buffer) < batch_size:
                print(f"Not enough data for training. Buffer size: {len(replay_buffer)}, need: {batch_size}")
                continue

            print(f"Training on {len(replay_buffer)} experiences from {games_per_iteration} games...")
            net.train()
            total_policy_loss = 0
            total_value_loss = 0
            total_loss_sum = 0

            # Train for multiple epochs on ALL data from this iteration
            for epoch in range(training_epochs):
                states, target_policies, target_values = replay_buffer.sample(batch_size)

                states_tensor = torch.FloatTensor(states).to(device)
                target_policies_tensor = torch.FloatTensor(target_policies).to(device)
                target_values_tensor = torch.FloatTensor(target_values).to(device)

                pred_policy_logits, pred_values = net(states_tensor)

                policy_loss = policy_loss_fn(pred_policy_logits, target_policies_tensor)
                value_loss = value_loss_fn(pred_values, target_values_tensor)
                total_loss = policy_loss + value_loss

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_loss_sum += total_loss.item()

            # Average losses across epochs
            avg_policy_loss = total_policy_loss / training_epochs
            avg_value_loss = total_value_loss / training_epochs
            avg_total_loss = total_loss_sum / training_epochs

            print(f"Iteration {iteration} Training Complete:")
            print(f"  Avg Total Loss: {avg_total_loss:.4f}")
            print(f"  Avg Policy Loss: {avg_policy_loss:.4f}")
            print(f"  Avg Value Loss: {avg_value_loss:.4f}")

            # PURGE buffer after successful training
            print(f"  Purging buffer (had {len(replay_buffer)} experiences)")
            replay_buffer = ReplayBuffer(capacity=buffer_size)
            print(f"  Fresh buffer created for next iteration")

        # Periodic logging and saving
        if (episode + 1) % 50 == 0:
            current_iter = ((episode - start_episode) // games_per_iteration) + 1
            games_in_iter = ((episode - start_episode) % games_per_iteration) + 1
            print(f"Episode {episode + 1}/{start_episode + num_episodes} | Iteration {current_iter} | Game {games_in_iter}/{games_per_iteration}")

        if (episode + 1) % 500 == 0:
            save_dir = "saved_models_az"
            os.makedirs(save_dir, exist_ok=True)
            model_path = os.path.join(save_dir, f"alphazero_connect4_e{episode + 1}.pth")
            torch.save(net.state_dict(), model_path)
            print(f"Saved model to `{model_path}`")

    env.close()
    print("Training finished.")

if __name__ == "__main__":
    train_alphazero()
