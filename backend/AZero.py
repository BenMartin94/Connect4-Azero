import random
import collections
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pettingzoo.classic import connect_four_v3
from pettingzoo.utils.agent_selector import agent_selector

def prepare_state(observation, player_id):
    """
    Adds a third channel to the observation representing the current player's ID.
    Channel 0: Current player's pieces
    Channel 1: Opponent's pieces
    Channel 2: A plane filled with the current player's ID (0 or 1).
    """
    state = observation.astype(np.float32)

    # Create the third channel filled with the player's ID
    turn_plane = np.full_like(state[:, :, 0], fill_value=player_id, dtype=np.float32)
    turn_plane = np.expand_dims(turn_plane, axis=2)

    # Concatenate the player pieces and the turn plane
    full_state = np.concatenate((state, turn_plane), axis=2)

    # Transpose to (C, H, W) for PyTorch
    return np.transpose(full_state, (2, 0, 1))

def clone_env(source_env):
    """
    Creates a new environment and manually copies the state from the source.
    This is a workaround for environments that don't implement set_state() or have
    issues with deepcopy.
    """
    cloned_env = connect_four_v3.env(render_mode=source_env.render_mode)

    # Reset the cloned environment first so it's in a valid state
    cloned_env.reset()

    # Access the raw, unwrapped environment to get/set internal state
    source = source_env.unwrapped
    clone = cloned_env.unwrapped

    # Copy the essential state variables
    clone.agents = list(source.agents)
    clone.possible_agents = list(source.possible_agents)

    # Copy the agent selector state properly
    # The agent_selector keeps track of the current agent index internally
    clone._agent_selector = agent_selector(list(source.agents))

    # Manually advance the agent selector to match the source state
    # We need to step through until we reach the same agent as the source
    source_agent = source.agent_selection
    current_agent = clone._agent_selector.next()  # Get the first agent

    # Keep advancing until we match the source agent
    while current_agent != source_agent:
        current_agent = clone._agent_selector.next()

    # Set the agent_selection to match the source
    clone.agent_selection = source.agent_selection

    clone.board = source.board.copy()
    clone.rewards = source.rewards.copy()
    clone.terminations = source.terminations.copy()
    clone.truncations = source.truncations.copy()
    clone._cumulative_rewards = source._cumulative_rewards.copy()

    return cloned_env

class AlphaZeroNet(nn.Module):
    def __init__(self, input_channels=3, board_height=6, board_width=7, num_actions=7, hidden_dim=256):
        super(AlphaZeroNet, self).__init__()

        # Shared convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # Calculate flattened dimension after convolutions
        self.flattened_dim = 256 * board_height * board_width

        # Policy head (action probabilities)
        self.policy_conv = nn.Conv2d(256, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * board_height * board_width, num_actions)

        # Value head (position evaluation)
        self.value_conv = nn.Conv2d(256, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * board_height * board_width, hidden_dim)
        self.value_fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # Input shape: (batch_size, C, H, W)


        # Shared convolutional layers
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)  # Flatten
        policy = self.policy_fc(policy)
        #policy = F.log_softmax(policy, dim=1)

        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)  # Flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

class ReplayBuffer:
    """
    A simple replay buffer for storing self-play data for AlphaZero.
    """
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, policy, value):
        """
        Adds a new experience to the buffer.
        Args:
            state: The game state observation.
            policy: The MCTS policy (visit counts distribution).
            value: The final game outcome (+1, -1, or 0) from this state's perspective.
        """
        self.buffer.append((state, policy, value))

    def sample(self, batch_size):
        """
        Samples a batch of experiences from the buffer.
        Returns:
            A tuple of (states, policies, values) as numpy arrays.
        """
        if batch_size > len(self.buffer):
            batch_size = len(self.buffer)

        batch = random.sample(self.buffer, batch_size)
        states, policies, values = zip(*batch)

        # Stack into numpy arrays for training
        return np.array(states), np.array(policies), np.array(values).reshape(-1, 1)

    def __len__(self):
        return len(self.buffer)

class MCTSNode:
    def __init__(self, state, env, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visit_count = 0
        self.total_value = 0
        self.prior_prob = 0
        self.env = env
        self.nactions = env.action_spaces[env.agent_selection].n
        self.current_player = env.agent_selection
        if parent is not None:
            assert parent.current_player != self.current_player, "Parent and child should represent different players."

    def get_Q_value(self):
        """Returns the average value of this node."""
        if self.visit_count == 0:
            return 0
        return self.total_value / self.visit_count

    def select(self, c_puct=1.0):
        max_puct = -float('inf')
        best_action = -1
        best_child = None
        for action, child in self.children.items():
            # Use the NEGATIVE of the child's Q-value because it represents the opponent's perspective.
            q_value = -child.get_Q_value()

            # The exploration term U
            u_value = c_puct * child.prior_prob * (self.visit_count ** 0.5) / (1 + child.visit_count)

            puct_value = q_value + u_value

            if puct_value > max_puct:
                max_puct = puct_value
                best_action = action
                best_child = child

        return best_action, best_child

    def is_expanded(self):
        return len(self.children) > 0

    def expand(self, action_priors):
        for action, prob in action_priors:
            if action not in self.children:
                # Create a new environment to simulate the action
                new_env = clone_env(self.env)
                new_env.step(action)

                # After stepping, the environment switches to the next player
                # We need to observe the state from the new current player's perspective
                if new_env.agent_selection:  # Check if there's still an active agent
                    obs = new_env.observe(new_env.agent_selection)
                    player_id = new_env.possible_agents.index(new_env.agent_selection)
                    prepared_state = prepare_state(obs['observation'], player_id)
                else:
                    # Game might be over, use last observation
                    obs, reward, terminated, truncated, info = new_env.last()
                    # For terminal states, we still need to prepare the state properly
                    player_id = new_env.possible_agents.index(new_env.agent_selection) if new_env.agent_selection else 0
                    prepared_state = prepare_state(obs['observation'], player_id)

                self.children[action] = MCTSNode(prepared_state, new_env, parent=self)
                self.children[action].prior_prob = prob

    def backpropagate(self, value):
        self.visit_count += 1
        self.total_value += value
        if self.parent:
            # The value is from the perspective of the current player, so we negate it for the parent.
            self.parent.backpropagate(-value)

def mcts_search(root_node, net, num_simulations=100):
    """
    Performs MCTS search from the root node to determine the best action.
    """
    for _ in range(num_simulations):
        node = root_node

        # 1. Select
        # Traverse the tree until a leaf node is found
        while node.is_expanded():
            action, node = node.select()
            if node is None: # Should not happen in a normal game unless there are no valid moves
                break
        if node is None:
            assert False, "MCTS reached a node with no valid moves."

        # Check if the game ended at the selected node
        # The environment state is managed inside each node
        current_env = node.env
        agent_id = current_env.agent_selection
        assert agent_id == node.current_player, "Environment's current player does not match node's player."
        _, reward, terminated, truncated, _ = current_env.last()
        done = terminated or truncated

        value = 0
        if done:
            # Game is over, the value is the reward from the perspective of the current player
            # In a zero-sum game, reward for the winner is +1, loser is -1
            value = reward
        else:
            # 2. Expand & Evaluate
            # Use the network to get policy and value for the leaf node
            obs = current_env.observe(agent_id)
            state_rep = prepare_state(obs['observation'], current_env.possible_agents.index(agent_id))
            state_tensor = torch.FloatTensor(state_rep).unsqueeze(0)

            net.eval() # Set model to evaluation mode
            with torch.no_grad():
                policy_logits, value_tensor = net(state_tensor)

            value = value_tensor.item()

            # Get valid actions and apply mask to policy
            action_mask = obs['action_mask']
            valid_actions = [i for i, legal in enumerate(action_mask) if legal]

            # Mask invalid actions before softmax
            masked_logits = policy_logits[0].clone()
            masked_logits[torch.tensor(action_mask) == 0] = -float('inf')

            action_probs = F.softmax(masked_logits, dim=0)

            # Create a list of (action, probability) for valid actions
            action_priors = []
            for action in valid_actions:
                action_priors.append((action, action_probs[action].item()))

            if action_priors:
                node.expand(action_priors)

        # 3. Backpropagate
        # The value is from the perspective of the node's current player.
        # The backpropagate method handles negating it for the parent.
        node.backpropagate(value)

    # After all simulations, create a proper policy vector for all actions
    num_actions = root_node.nactions
    visit_counts = np.zeros(num_actions)

    # Fill in visit counts for explored actions
    for action, child in root_node.children.items():
        visit_counts[action] = child.visit_count

    # Create a probability distribution from visit counts
    if np.sum(visit_counts) == 0:
        # If no visits, fall back to a uniform distribution over valid actions
        # Get valid actions from the environment
        current_env = root_node.env
        obs, _, _, _, _ = current_env.last()
        action_mask = obs['action_mask'] if 'action_mask' in obs else np.ones(num_actions)
        valid_actions = np.where(action_mask == 1)[0]

        if len(valid_actions) == 0:
            return -1, np.zeros(num_actions)  # No valid moves

        # Uniform distribution over valid actions
        policy_probs = np.zeros(num_actions)
        policy_probs[valid_actions] = 1.0 / len(valid_actions)
        action = np.random.choice(valid_actions)
        return action, policy_probs

    # Normalize visit counts to get policy probabilities
    policy_probs = visit_counts / np.sum(visit_counts)

    # Select best action (most visited)
    best_action = np.argmax(visit_counts)

    return best_action, policy_probs
