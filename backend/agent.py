from abc import ABC, abstractmethod
from typing import List, Any

class Connect4Agent(ABC):
    """
    An abstract base class for a Connect 4 agent.

    This class defines the essential methods that any Connect 4 agent should
    implement. It serves as a template for creating different types of agents,
    such as random agents, rule-based agents, or machine learning agents.
    """

    def __init__(self, name: str = "AbstractAgent"):
        """
        Initializes the agent.

        Args:
            name (str): The name of the agent.
        """
        self.name = name
        super().__init__()

    @abstractmethod
    def choose_action(self, observation: Any, **kwargs) -> int:
        """
        Chooses a column to drop a piece in based on the current board state.

        This method must be implemented by any concrete subclass.

        Args:
            observation (Any): The current state of the game board.
                               The format can vary (e.g., a 2D list, a NumPy array).
            **kwargs: Additional arguments that specific agents might need
                     (e.g., player_idx for MCTS agents, action_mask, etc.)

        Returns:
            int: The column number (e.g., 0-6) where the agent decides to play.
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> 'Connect4Agent':
        """
        Loads an agent's configuration or model from a file.

        This class method must be implemented by any concrete subclass. It allows
        for loading pre-trained models, saved strategies, or configurations.

        Args:
            path (str): The file path from which to load the agent.

        Returns:
            Connect4Agent: An instance of the agent loaded from the specified path.
        """
        pass

    def __str__(self) -> str:
        """
        Returns the name of the agent.
        """
        return self.name

