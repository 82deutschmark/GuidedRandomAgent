# agents/random.py
import random
import time
from typing import Any, Optional

from ..agent import Agent
from ..structs import FrameData, GameAction, GameState

# Define movement actions and their vector representations for directional logic
ACTION_VECTORS = {
    GameAction.ACTION1: (0, -1),  # UP
    GameAction.ACTION2: (0, 1),   # DOWN
    GameAction.ACTION3: (-1, 0),  # LEFT
    GameAction.ACTION4: (1, 0),   # RIGHT
}
VECTOR_TO_ACTION = {v: k for k, v in ACTION_VECTORS.items()}
MOVEMENT_ACTIONS = list(ACTION_VECTORS.keys())


class Random(Agent):
    """
    An agent that uses momentum and wall-bumping logic for movement.
    - movement_momentum: Prefers to continue in the last successful direction.
    - if_no_grid_change_assume_wall_bump: If a move doesn't change the grid,
      it assumes a wall was hit and changes direction.
    """

    MAX_ACTIONS = 1000

    _character_dir: Optional[GameAction]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        seed = int(time.time() * 1000000) + hash(self.game_id) % 1000000
        random.seed(seed)
        # Stores the last successful movement action to maintain momentum
        self._character_dir = None

    @property
    def name(self) -> str:
        # Add a suffix to distinguish this implementation
        return f"{super().name}.player_movement"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        """Decide if the agent is done playing or not."""
        return any(
            [
                latest_frame.state is GameState.WIN,
                # uncomment to only let the agent play one time
                # latest_frame.state is GameState.GAME_OVER,
            ]
        )

    # --- Directional Helper Methods ---

    def _get_relative_left(self, direction: GameAction) -> GameAction:
        """Calculates the action for a 90-degree left turn."""
        if direction not in ACTION_VECTORS:
            return random.choice(MOVEMENT_ACTIONS)
        x, y = ACTION_VECTORS[direction]
        new_vec = (-y, x)  # (x,y) -> (-y,x) is a 90 degree left rotation
        return VECTOR_TO_ACTION[new_vec]

    def _get_relative_right(self, direction: GameAction) -> GameAction:
        """Calculates the action for a 90-degree right turn."""
        if direction not in ACTION_VECTORS:
            return random.choice(MOVEMENT_ACTIONS)
        x, y = ACTION_VECTORS[direction]
        new_vec = (y, -x)  # (x,y) -> (y,-x) is a 90 degree right rotation
        return VECTOR_TO_ACTION[new_vec]

    def _get_opposite(self, direction: GameAction) -> GameAction:
        """Calculates the action for a 180-degree turn."""
        if direction not in ACTION_VECTORS:
            return random.choice(MOVEMENT_ACTIONS)
        x, y = ACTION_VECTORS[direction]
        new_vec = (-x, -y)  # (x,y) -> (-x,-y) is a 180 degree rotation
        return VECTOR_TO_ACTION[new_vec]

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        """Choose a movement action based on momentum and collision detection."""
        # If game is over or not started, reset
        if latest_frame.state in [GameState.NOT_PLAYED, GameState.GAME_OVER]:
            self._character_dir = None  # Reset momentum on game reset
            action = GameAction.RESET
            action.reasoning = "Resetting game and agent state."
            return action

        # --- Analyze the result of the last action ---
        last_move_succeeded = True
        # Need at least two frames to compare grid state
        if len(frames) > 1:
            last_action = frames[-1].action_input.id
            if last_action in MOVEMENT_ACTIONS:
                # Feature: if_no_grid_change_assume_wall_bump
                if frames[-1].frame == frames[-2].frame:
                    last_move_succeeded = False

                # If the move was successful, update our current direction for momentum
                if last_move_succeeded:
                    self._character_dir = last_action

        # --- Choose the next action based on the analysis ---
        # If we have no direction yet (e.g., first move), pick a random one
        if self._character_dir is None:
            action = random.choice(MOVEMENT_ACTIONS)
            action.reasoning = "No momentum yet, picking a random initial direction."
            return action

        if last_move_succeeded:
            # Feature: movement_momentum
            # Apply MOMENTUM probabilities: 75% forward, 10% left, 10% right, 5% back
            forward_dir = self._character_dir
            left_dir = self._get_relative_left(self._character_dir)
            right_dir = self._get_relative_right(self._character_dir)
            back_dir = self._get_opposite(self._character_dir)

            choices = [forward_dir, left_dir, right_dir, back_dir]
            weights = [75, 10, 10, 5]
            reason = f"Momentum: Continuing forward from {self._character_dir.name}"
        else:
            # Feature: if_no_grid_change_assume_wall_bump
            # Apply WALL BUMP probabilities: 40% left, 40% right, 20% back
            left_dir = self._get_relative_left(self._character_dir)
            right_dir = self._get_relative_right(self._character_dir)
            back_dir = self._get_opposite(self._character_dir)

            choices = [left_dir, right_dir, back_dir]
            weights = [40, 40, 20]
            reason = f"Wall Bump: Turning from {self._character_dir.name}"

        action = random.choices(choices, weights=weights, k=1)[0]
        action.reasoning = {
            "strategy": reason,
            "choices": [c.name for c in choices],
            "weights": weights,
        }

        return action