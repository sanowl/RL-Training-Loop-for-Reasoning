from src.rewards.composite_reward import CompositeRewardFunction, RewardConfig
from src.rewards.correctness_reward import CorrectnessReward
from src.rewards.step_reward import StepRewardModel


def test_correctness_reward_matches_final_answer():
    reward = CorrectnessReward()
    prediction = "We compute carefully.\n#### 42"
    ground_truth = "Some steps\n#### 42"
    assert reward.score(prediction, ground_truth) == 1.0


def test_step_reward_rewards_arithmetic_and_final_format():
    model = StepRewardModel()
    steps = ["Compute <<3+4=7>>", "#### 7"]
    rewards = model.score_steps(steps)
    assert rewards[0] > 0.0
    assert rewards[1] > 0.0


def test_composite_reward_penalizes_too_short_outputs():
    reward_fn = CompositeRewardFunction(RewardConfig(min_length_threshold=5))
    result = reward_fn.compute(
        prediction="#### 3",
        ground_truth="#### 3",
        tokens_used=1,
    )
    assert result.total_reward == -1.0
