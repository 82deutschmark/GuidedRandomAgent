# guided_random_agent.py
# A continuously-learning agent with advanced object tracking. (Corrected Version 5)

import collections
import logging
import random
from typing import Any, Dict, List, Optional, Tuple, FrozenSet
import time

from ..agent import Agent
from ..structs import FrameData, GameAction, GameState


NBR4 = ((1,0), (-1,0), (0,1), (0,-1))

def flood(start, valid, W, H):
    """Iterative flood-fill generator to find a connected region of pixels."""
    q = collections.deque([start])
    seen = {start}
    while q:
        x, y = q.popleft()
        yield (x, y)
        for dx, dy in NBR4:
            nx, ny = x + dx, y + dy
            if (0 <= nx < W and 0 <= ny < H and
                (nx, ny) not in seen and valid(nx, ny)):
                seen.add((nx, ny))
                q.append((nx, ny))

def _decompose_into_rects(region):
    """Greedily decomposes a complex shape into a list of rectangles."""
    uncovered_pixels = set(region)
    rects = []
    while uncovered_pixels:
        start_y, start_x = min((p[1], p[0]) for p in uncovered_pixels)
        width = 1
        while (start_x + width, start_y) in uncovered_pixels:
            width += 1
        height = 1
        while True:
            can_extend_down = True
            for i in range(width):
                if (start_x + i, start_y + height) not in uncovered_pixels:
                    can_extend_down = False
                    break
            if can_extend_down:
                height += 1
            else:
                break
        rects.append(((start_x, start_y), (width, height)))
        for y_offset in range(height):
            for x_offset in range(width):
                uncovered_pixels.remove((start_x + x_offset, start_y + y_offset))
    rects.sort(key=lambda r: (r[0][1], r[0][0]))
    return rects

def get_structured_objects(pixel_grid: List[List[int]]) -> List[Dict[str, Any]]:
    """
    Analyzes a pixel grid and returns a raw list of structured object data.
    """
    H = len(pixel_grid)
    W = len(pixel_grid[0]) if H else 0
    if not (H and W): return []

    objects = []
    visited = [[False for _ in range(W)] for _ in range(H)]
    
    for y0 in range(H):
        for x0 in range(W):
            if visited[y0][x0]: continue
            color_id = pixel_grid[y0][x0]
            region = set(flood((x0, y0), lambda x, y: pixel_grid[y][x] == color_id, W, H))
            for x, y in region:
                visited[y][x] = True
            objects.append({"id": color_id, "region": region})

    for obj in objects:
        region = obj["region"]
        xs, ys = zip(*region)
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        obj["bounds"] = ((min_x, min_y), (max_x, max_y))
        w, h = max_x - min_x + 1, max_y - min_y + 1
        obj["size"] = (w, h)
        pixel_count = len(region)
        obj["pixel_count"] = pixel_count
        if pixel_count == 1:
            obj["type"] = "Pixel"
            obj["decomposed_rects"] = []
        elif pixel_count == w * h:
            obj["type"] = "Square" if w == h else "Line" if w == 1 or h == 1 else "Rect"
            obj["decomposed_rects"] = []
        else:
            obj["type"] = "Complex"
            obj["decomposed_rects"] = _decompose_into_rects(obj["region"])

    objects.sort(key=lambda p: (p["bounds"][0][1], p["bounds"][0][0]))
    return objects

logger = logging.getLogger(__name__)

# Define a type for the unique key of an action, including its arguments
ActionKey = Tuple[str, ...]
# Define a type for an object's unique pixel footprint
ObjectKey = FrozenSet[Tuple[int, int]]


class GuidedRandom(Agent):
    """
    A continuously learning agent that adjusts its action probabilities,
    tracks clickable objects, and includes feature budgeting to quit early
    on difficult levels.
    """
    MAX_ACTIONS = 40000

    # --- Feature Budgeting ---
    LEVEL_QUIT_STEPS = 13000
    MAX_PREV_LEVEL_STEPS = 5000

    # --- Heuristic Tuning for Action Types ---
    ACTION_TYPES_CHANGE_MIN = 0.1
    ACTION_TYPES_CHANGE_MAX = 5.0
    EFFECTIVE_ACTION_BONUS = 0.5
    INEFFECTIVE_ACTION_PENALTY = -0.1

    # --- Heuristic Tuning for Clickable Objects ---
    CLICK_WEIGHT_MIN = 0.1
    CLICK_WEIGHT_MAX = 5.0
    CLICK_EFFECTIVE_BONUS = 0.5
    CLICK_INEFFECTIVE_PENALTY = -0.1
    SPONTANEOUS_CHANGE_BUFF = 20.0

    # --- Movement Mode ---
    CYCLE_AGGRO_MOMENTUM = 100
    CYCLE_MOMENTUM = 100
    CYCLE_RANDOM = 100
    # ACTION1=UP, ACTION2=DOWN, ACTION3=LEFT, ACTION4=RIGHT
    MOMENTUM_PROBS = {
        GameAction.ACTION1: { GameAction.ACTION1: 0.675, GameAction.ACTION2: 0.025, GameAction.ACTION3: 0.150, GameAction.ACTION4: 0.150 },
        GameAction.ACTION2: { GameAction.ACTION1: 0.025, GameAction.ACTION2: 0.675, GameAction.ACTION3: 0.150, GameAction.ACTION4: 0.150 },
        GameAction.ACTION3: { GameAction.ACTION1: 0.150, GameAction.ACTION2: 0.150, GameAction.ACTION3: 0.675, GameAction.ACTION4: 0.025 },
        GameAction.ACTION4: { GameAction.ACTION1: 0.150, GameAction.ACTION2: 0.150, GameAction.ACTION3: 0.025, GameAction.ACTION4: 0.675 },
    }
    AGGRO_MOMENTUM_PROBS = {
        GameAction.ACTION1: { GameAction.ACTION1: 0.80, GameAction.ACTION3: 0.10, GameAction.ACTION4: 0.10, GameAction.ACTION2: 0.01 }, # UP -> UP, LEFT, RIGHT
        GameAction.ACTION2: { GameAction.ACTION2: 0.80, GameAction.ACTION3: 0.10, GameAction.ACTION4: 0.10, GameAction.ACTION1: 0.01 }, # DOWN -> DOWN, LEFT, RIGHT
        GameAction.ACTION3: { GameAction.ACTION3: 0.80, GameAction.ACTION1: 0.10, GameAction.ACTION2: 0.10, GameAction.ACTION4: 0.01 }, # LEFT -> LEFT, UP, DOWN
        GameAction.ACTION4: { GameAction.ACTION4: 0.80, GameAction.ACTION1: 0.10, GameAction.ACTION2: 0.10, GameAction.ACTION3: 0.01 }, # RIGHT -> RIGHT, UP, DOWN
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # --- Feature Budgeting State ---
        self.current_level_steps = 0
        self.last_level_steps = 0
        self.last_score = 0

        # --- Action Type Chances (Weights) ---
        self.arrow_keys_chance = 1.0
        self.spacebar_chance = 1.0
        self.click_chance = 1.0

        # --- Learning & State Tracking ---
        self.ineffective_actions_by_grid: Dict[str, List[ActionKey]] = collections.defaultdict(list)
        self._last_action_key: Optional[ActionKey] = None
        self._last_action_type: Optional[str] = None
        self._last_grid_key: str = ""

        # --- Clickable Object Tracking ---
        self.active_clickable_objects: Dict[ObjectKey, Dict[str, Any]] = {}
        self._last_clicked_object_key: Optional[ObjectKey] = None

        # --- Movement Mode State ---
        self.movement_mode = "aggro_momentum"
        self.steps_in_current_mode = 0
        self.last_arrow_action: Optional[GameAction] = None

    def is_done(self, frames: List[FrameData], latest_frame: FrameData) -> bool:
        if latest_frame.state is GameState.WIN:
            if self.current_level_steps > 0:
                logger.info(f"Final level completed in {self.current_level_steps} steps. Game won!")
            return True

        if self.current_level_steps > self.LEVEL_QUIT_STEPS:
            logger.warning(
                f"Quitting game: current level steps ({self.current_level_steps}) "
                f"exceeded budget ({self.LEVEL_QUIT_STEPS})."
            )
            return True

        if self.last_level_steps > self.MAX_PREV_LEVEL_STEPS:
            logger.warning(
                f"Quitting game: previous level steps ({self.last_level_steps}) "
                f"exceeded budget ({self.MAX_PREV_LEVEL_STEPS})."
            )
            return True
            
        return False

    def choose_action(self, frames: List[FrameData], latest_frame: FrameData) -> GameAction:
        if self.action_counter > 0 and latest_frame.score > self.last_score:
            logger.info(f"Level completed in {self.current_level_steps} steps.")
            self.last_level_steps = self.current_level_steps
            self.current_level_steps = 0
            self.last_score = latest_frame.score
        
        self.current_level_steps += 1
        
        time.sleep(0.1)
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET

        if self.action_counter > 0 and not latest_frame.full_reset:
            prev_grid = self._get_grid(frames[-2])
            current_grid = self._get_grid(latest_frame)
            grid_changed = (self._grid_to_key(prev_grid) != self._grid_to_key(current_grid))
            self._learn_from_last_action(grid_changed)

        return self._choose_and_prepare_action(latest_frame)

    def _learn_from_last_action(self, grid_changed: bool) -> None:
        if not self._last_action_type: return

        change = self.EFFECTIVE_ACTION_BONUS if grid_changed else self.INEFFECTIVE_ACTION_PENALTY
        self._update_action_chance(self._last_action_type, change)

        if self._last_action_type == "click" and self._last_clicked_object_key:
            if self._last_clicked_object_key in self.active_clickable_objects:
                obj_data = self.active_clickable_objects[self._last_clicked_object_key]
                obj_change = self.CLICK_EFFECTIVE_BONUS if grid_changed else self.CLICK_INEFFECTIVE_PENALTY
                obj_data["weight"] = max(self.CLICK_WEIGHT_MIN, min(self.CLICK_WEIGHT_MAX, obj_data["weight"] + obj_change))

        if not grid_changed and self._last_action_key:
            self.ineffective_actions_by_grid[self._last_grid_key].append(self._last_action_key)

    def _choose_and_prepare_action(self, latest_frame: FrameData) -> GameAction:
        self.steps_in_current_mode += 1
        if self.movement_mode == "aggro_momentum" and self.steps_in_current_mode > self.CYCLE_AGGRO_MOMENTUM:
            self.movement_mode = "momentum"
            self.steps_in_current_mode = 0
            logger.info(f"Switching to MOMENTUM movement mode for {self.CYCLE_MOMENTUM} steps.")
        elif self.movement_mode == "momentum" and self.steps_in_current_mode > self.CYCLE_MOMENTUM:
            self.movement_mode = "random"
            self.steps_in_current_mode = 0
            logger.info(f"Switching to RANDOM movement mode for {self.CYCLE_RANDOM} steps.")
        elif self.movement_mode == "random" and self.steps_in_current_mode > self.CYCLE_RANDOM:
            self.movement_mode = "aggro_momentum"
            self.steps_in_current_mode = 0
            logger.info(f"Switching to AGGRO_MOMENTUM movement mode for {self.CYCLE_AGGRO_MOMENTUM} steps.")

        current_grid = self._get_grid(latest_frame)
        current_grid_key = self._grid_to_key(current_grid)
        ineffective_keys = frozenset(self.ineffective_actions_by_grid[current_grid_key])
        
        self._update_and_track_objects(current_grid)
        self._last_clicked_object_key = None

        for _ in range(20):
            action_type = random.choices(
                population=["arrow", "space", "click"],
                weights=[self.arrow_keys_chance, self.spacebar_chance, self.click_chance],
                k=1
            )[0]

            action: Optional[GameAction] = None
            action_data: Dict[str, Any] = {"game_id": self.game_id}

            if action_type == "arrow":
                action = self._choose_arrow_action(ineffective_keys)
            elif action_type == "space":
                space_key = (GameAction.ACTION5.name,)
                if space_key not in ineffective_keys:
                    action = GameAction.ACTION5
            elif action_type == "click":
                click_result = self._pick_weighted_click_action(ineffective_keys)
                if click_result:
                    action, action_data = click_result
            
            if action is None:
                continue

            action.set_data(action_data)
            self._last_action_key = self._get_action_key(action)
            self._last_action_type = action_type
            self._last_grid_key = current_grid_key
            return action
        
        logger.warning("Could not find an effective action after 20 tries. Picking a random one.")
        fallback_action = random.choice([a for a in GameAction if a is not GameAction.RESET])
        fallback_action.set_data({"game_id": self.game_id})
        return fallback_action

    def _choose_arrow_action(self, ineffective_keys: FrozenSet[ActionKey]) -> Optional[GameAction]:
        """
        Chooses a movement action based on the current movement mode,
        filtering out known ineffective actions.
        """
        candidates: List[GameAction] = []
        weights: List[float] = []

        if self.movement_mode == "random" or self.last_arrow_action is None:
            candidates = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4]
            weights = [0.25] * 4
        elif self.movement_mode == "momentum":
            probs = self.MOMENTUM_PROBS[self.last_arrow_action]
            candidates, weights = list(probs.keys()), list(probs.values())
        elif self.movement_mode == "aggro_momentum":
            probs = self.AGGRO_MOMENTUM_PROBS[self.last_arrow_action]
            candidates, weights = list(probs.keys()), list(probs.values())

        valid_candidates: List[GameAction] = []
        valid_weights: List[float] = []
        for action, weight in zip(candidates, weights):
            if self._get_action_key(action) not in ineffective_keys:
                valid_candidates.append(action)
                valid_weights.append(weight)

        if not valid_candidates:
            return None

        chosen_action = random.choices(population=valid_candidates, weights=valid_weights, k=1)[0]
        self.last_arrow_action = chosen_action
        return chosen_action

    def _update_and_track_objects(self, current_grid: List[List[int]]) -> None:
        for obj_data in self.active_clickable_objects.values():
            obj_data["temp_buff"] = 0.0

        if not current_grid:
            self.active_clickable_objects.clear()
            return

        current_objects_map = {
            frozenset(obj["region"]): obj for obj in get_structured_objects(current_grid)
            if obj["type"] != "Complex" and obj["size"][0] >= 2 and obj["size"][1] >= 2
        }
        current_keys = set(current_objects_map.keys())

        stale_keys = [key for key in self.active_clickable_objects if key not in current_keys]
        for key in stale_keys:
            del self.active_clickable_objects[key]

        for key, new_obj_data in current_objects_map.items():
            if key not in self.active_clickable_objects:
                self.active_clickable_objects[key] = {
                    "color_id": new_obj_data["id"], "weight": 1.0,
                    "bounds": new_obj_data["bounds"], "temp_buff": 0.0,
                }
            else:
                stored_obj = self.active_clickable_objects[key]
                new_color, old_color = new_obj_data["id"], stored_obj["color_id"]
                if new_color != old_color and key != self._last_clicked_object_key:
                    logger.info(f"Spontaneous change detected! Buffing object at {stored_obj['bounds'][0]}.")
                    stored_obj["temp_buff"] = self.SPONTANEOUS_CHANGE_BUFF
                stored_obj["color_id"] = new_color

    def _pick_weighted_click_action(self, ineffective_keys: FrozenSet[ActionKey]) -> Optional[Tuple[GameAction, Dict[str, Any]]]:
        """
        Picks a click target based on learned weights, filtering out
        known ineffective clicks.
        """
        if not self.active_clickable_objects:
            return None

        candidate_keys = list(self.active_clickable_objects.keys())
        weights = [obj["weight"] + obj.get("temp_buff", 0.0) for obj in self.active_clickable_objects.values()]

        valid_candidates, valid_weights = [], []
        for obj_key, weight in zip(candidate_keys, weights):
            (x, y), _ = self.active_clickable_objects[obj_key]["bounds"]
            click_action_key = (GameAction.ACTION6.name, str(x), str(y))
            if click_action_key not in ineffective_keys:
                valid_candidates.append(obj_key)
                valid_weights.append(weight)
        
        if not valid_candidates:
            return None

        chosen_key = random.choices(population=valid_candidates, weights=valid_weights, k=1)[0]
        self._last_clicked_object_key = chosen_key

        (x, y), _ = self.active_clickable_objects[chosen_key]["bounds"]
        action_data = {"x": x, "y": y, "game_id": self.game_id}
        return (GameAction.ACTION6, action_data)

    # --------------- Helper Methods ---------------

    def _update_action_chance(self, action_type: str, change: float) -> None:
        if action_type == "arrow":
            self.arrow_keys_chance = max(self.ACTION_TYPES_CHANGE_MIN, min(self.ACTION_TYPES_CHANGE_MAX, self.arrow_keys_chance + change))
        elif action_type == "space":
            self.spacebar_chance = max(self.ACTION_TYPES_CHANGE_MIN, min(self.ACTION_TYPES_CHANGE_MAX, self.spacebar_chance + change))
        elif action_type == "click":
            self.click_chance = max(self.ACTION_TYPES_CHANGE_MIN, min(self.ACTION_TYPES_CHANGE_MAX, self.click_chance + change))

    def _get_grid(self, frame: FrameData) -> List[List[int]]:
        if frame.is_empty() or not frame.frame: return []
        grid = frame.frame[0] if isinstance(frame.frame[0], list) else frame.frame
        return grid or []

    def _grid_to_key(self, grid: List[List[int]]) -> str:
        return str(grid)

    def _get_action_key(self, action: GameAction) -> ActionKey:
        if action.is_complex() and action.action_data:
            return (action.name, str(action.action_data.x), str(action.action_data.y))
        else:
            return (action.name,)
