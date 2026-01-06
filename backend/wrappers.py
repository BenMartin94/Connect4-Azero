"""
Agent wrapper classes that implement the Connect4Agent interface
for different types of trained models.
"""

import torch
try:
    from .agent import Connect4Agent
    from .AZero import AlphaZeroNet, MCTSNode, mcts_search, clone_env, prepare_state
except ImportError:
    from agent import Connect4Agent
    from AZero import AlphaZeroNet, MCTSNode, mcts_search, clone_env, prepare_state
from pettingzoo.classic import connect_four_v3
import random


class MCTSAgentWrapper(Connect4Agent):
    """Wrapper for MCTS AlphaZero agent from Ben_MCTS.py"""

    def __init__(self, name: str = "MCTS_Agent", num_simulations: int = 100):
        super().__init__(name)
        self.net = None
        self.num_simulations = num_simulations
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def choose_action(self, observation, **kwargs) -> int:
        """
        Chooses action using MCTS search.

        Args:
            observation: PettingZoo observation dict
            **kwargs: Additional arguments, expects 'player_idx' for proper state representation

        Returns:
            int: Column to play (0-6)
        """
        if self.net is None:
            raise RuntimeError("Agent not loaded. Call load() first.")

        env = kwargs.get('env')

        # Get player index from kwargs, default to 0 if not provided
        player_idx = kwargs.get('player_idx', 0)
        state_repr = prepare_state(observation['observation'], player_idx)

        # Perform MCTS search
        root_node = MCTSNode(state=state_repr, env=clone_env(env))
        action, _ = mcts_search(root_node, self.net, self.num_simulations)

        return action

    @classmethod
    def load(cls, path: str) -> 'MCTSAgentWrapper':
        """
        Load MCTS agent from saved model file.

        Args:
            path: Path to the saved AlphaZero model (.pth file)

        Returns:
            MCTSAgentWrapper: Loaded agent
        """
        instance = cls()

        # Initialize the network
        env = connect_four_v3.env()
        instance.net = AlphaZeroNet(input_channels=3, num_actions=env.action_space('player_0').n)

        # Load the model
        instance.net.load_state_dict(torch.load(path, map_location=instance.device))
        instance.net.to(instance.device)
        instance.net.eval()

        instance.name = f"MCTS_Agent_{path.split('/')[-1].replace('.pth', '')}"

        return instance


class RandomAgentWrapper(Connect4Agent):
    """Random agent for testing purposes"""

    def __init__(self, name: str = "Random_Agent"):
        super().__init__(name)

    def choose_action(self, observation, **kwargs) -> int:
        """
        Chooses random legal action.

        Args:
            observation: PettingZoo observation dict with 'action_mask'
            **kwargs: Additional arguments (unused by random agent)

        Returns:
            int: Random legal column to play
        """
        action_mask = observation['action_mask']
        legal_actions = [i for i, legal in enumerate(action_mask) if legal == 1]
        return random.choice(legal_actions) if legal_actions else 0

    @classmethod
    def load(cls, path: str) -> 'RandomAgentWrapper':
        """
        Load random agent (no actual loading needed).

        Args:
            path: Ignored for random agent

        Returns:
            RandomAgentWrapper: Random agent instance
        """
        return cls()
