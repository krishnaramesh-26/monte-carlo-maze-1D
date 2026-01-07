from one_d_maze import OneDMaze, Policy
import random

env = OneDMaze()
policy = Policy()

num_episodes = 100
gamma = 0.99
alpha = 0.1

def test_policy(policy, env, num_tests=5, label=""):
    """Run test episodes without updating policy, return average steps."""
    print(f"\n{'='*50}")
    print(f"TESTING POLICY {label}")
    print(f"Current theta: {policy.theta}")
    print(f"Action probabilities (P(right)) per state:")
    for s in range(4):
        p_right = policy.sigmoid(policy.theta[s])
        print(f"  State {s}: P(right)={p_right:.3f}, P(left)={1-p_right:.3f}")
    
    total_steps = 0
    for test in range(num_tests):
        state = env.reset()
        done = False
        steps = 0
        actions = []
        while not done:
            action = policy.sample_action(state)
            actions.append('R' if action == 1 else 'L')
            state, _, done = env.step(action)
            steps += 1
        total_steps += steps
        print(f"  Test {test+1}: {steps} steps, actions: {''.join(actions)}")
    
    avg_steps = total_steps / num_tests
    print(f"Average steps to goal: {avg_steps:.1f}")
    print(f"{'='*50}\n")
    return avg_steps

# Test BEFORE training
test_policy(policy, env, num_tests=5, label="BEFORE TRAINING")

# Training loop
print("TRAINING...")
for episode in range(num_episodes):
    state = env.reset()
    done = False
    trajectory = []
    step_number = 0

    while not done:
        action = policy.sample_action(state)
        next_state, reward, done = env.step(action)
        step_number += 1
        trajectory.append((state, action, reward))
        state = next_state

    # Compute returns for this episode
    returns = []
    G = 0
    for (_, _, r) in reversed(trajectory):
        G = r + gamma * G
        returns.insert(0, G)

    # Policy gradient update per (state, action) with return Gt
    def update_theta(state, action, Gt):
        p_right = policy.sigmoid(policy.theta[state])
        grad = action - p_right  # simplified log probability formula
        policy.theta[state] += alpha * Gt * grad  # move in direction of gradient

    for (s, a, _), Gt in zip(trajectory, returns):
        update_theta(s, a, Gt)

    # Print progress every 10 episodes
    if (episode + 1) % 10 == 0:
        print(f"Episode {episode+1}: {step_number} steps, theta: {{{', '.join(f'{k}: {v:.2f}' for k, v in policy.theta.items())}}}")

# Test AFTER training
test_policy(policy, env, num_tests=5, label="AFTER TRAINING")