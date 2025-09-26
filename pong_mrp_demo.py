# pong_mrp_demo.py
from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple, List, Optional

WIDTH = 5
HEIGHT = 5
PADDLE_X = WIDTH - 1
GAMMA = 0.9

class Action(Enum):
    UP = auto()
    DOWN = auto()
    STAY = auto()

@dataclass
class State:
    ball_x: int
    ball_y: int
    vel_x: int
    vel_y: int
    paddle_y: int

def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))

def step(state: State, action: Action) -> Tuple[State, int, dict]:
    if action == Action.UP:
        paddle_y = clamp(state.paddle_y - 1, 0, HEIGHT - 1)
    elif action == Action.DOWN:
        paddle_y = clamp(state.paddle_y + 1, 0, HEIGHT - 1)
    else:
        paddle_y = state.paddle_y

    next_x = state.ball_x + state.vel_x
    next_y = state.ball_y + state.vel_y

    info = {"event": None}

    if next_y < 0:
        next_y = 1
        vel_y = +1
    elif next_y > HEIGHT - 1:
        next_y = HEIGHT - 2
        vel_y = -1
    else:
        vel_y = state.vel_y

    vel_x = state.vel_x
    reward = 0

    if next_x >= PADDLE_X:
        if paddle_y == next_y:
            next_x = PADDLE_X - 1
            vel_x = -1
            reward = +1
            info["event"] = "HIT"
        else:
            reward = -1
            info["event"] = "MISS"
            next_x, next_y = 2, 2
            vel_x, vel_y = -1, state.vel_y

    if next_x < 0:
        next_x = 1
        vel_x = +1

    next_state = State(next_x, next_y, vel_x, vel_y, paddle_y)
    return next_state, reward, info

def compute_return(rewards: List[int], gamma: float = GAMMA) -> float:
    G = 0.0
    power = 0
    for r in rewards:
        G += (gamma ** power) * r
        power += 1
    return G

def choose_action(state: State, force_miss_on_next_approach: bool) -> Action:
    if state.vel_x > 0 and state.ball_x >= PADDLE_X - 2:
        if force_miss_on_next_approach:
            if state.paddle_y < HEIGHT - 1:
                return Action.DOWN
            else:
                return Action.UP
        if state.paddle_y < state.ball_y:
            return Action.DOWN
        elif state.paddle_y > state.ball_y:
            return Action.UP
        else:
            return Action.STAY

    center = HEIGHT // 2
    if state.paddle_y < center:
        return Action.DOWN
    elif state.paddle_y > center:
        return Action.UP
    else:
        return Action.STAY

def run_demo(max_steps: int = 40) -> None:
    state = State(ball_x=3, ball_y=2, vel_x=+1, vel_y=0, paddle_y=2)
    rewards: List[int] = []
    events: List[Optional[str]] = []

    print("\\n=== Pong MRP Demo (WIDTH=5, HEIGHT=5, γ=0.9) ===")
    print(f"{'t':>2} | {'ball':>9} | {'vel':>7} | {'paddle_y':>8} | {'action':>5} | {'reward':>6} | {'event':>6}")
    print("-" * 70)

    hits_observed = 0

    for t in range(max_steps):
        force_miss = (hits_observed >= 2)
        action = choose_action(state, force_miss_on_next_approach=force_miss)
        next_state, r, info = step(state, action)

        event = info.get("event")
        if event == "HIT":
            hits_observed += 1

        rewards.append(r)
        events.append(event)

        print(f"{t:>2} | ({state.ball_x:>1},{state.ball_y:>1})→({next_state.ball_x:>1},{next_state.ball_y:>1})"
              f" | ({state.vel_x:+d},{state.vel_y:+d}) | {state.paddle_y:>8} | "
              f"{action.name:>5} | {r:>6} | {str(event or ''):>6}")

        state = next_state

        if events.count('HIT') >= 2 and events.count('MISS') >= 1:
            break

    G = compute_return(rewards, gamma=GAMMA)
    nonzero = [r for r in rewards if r != 0]
    G_nonzero = compute_return(nonzero, gamma=GAMMA)

    print("\\nRewards over steps:", rewards)
    print("Non-zero rewards only:", nonzero)
    print(f"Discounted Return G (all steps, γ={GAMMA}): {G:.4f}")
    print(f"Discounted Return G (non-zero only, γ={GAMMA}): {G_nonzero:.4f}")

if __name__ == "__main__":
    run_demo()
