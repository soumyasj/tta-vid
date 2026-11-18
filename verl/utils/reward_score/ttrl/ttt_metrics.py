from collections import Counter
from typing import List
import math
from verl.utils.reward_score.ttrl.auto_extract import auto_extract
from verl.utils.reward_score.ttrl.auto_verify import auto_verify
from collections import defaultdict
from verl.utils.reward_score.ttrl.openended import canonicalize_answers
from verl.utils.reward_score.ttrl.vqa_normalizer import VQANormalizer

import re
import random

# Matches things like <|im_end|>, <|endoftext|>, etc.
SPECIAL_TOKEN_PATTERN = re.compile(r"<\|.*?\|>")

ANSWER_PATTERN = re.compile(
    r"answer\s*:\s*(.*)",
    re.IGNORECASE | re.DOTALL
)

def extract_answer_openended(text: str) -> str:
    if not text:
        return ""

    # 1. Remove generation artifacts
    text = SPECIAL_TOKEN_PATTERN.sub("", text)

    # 2. Normalize whitespace early
    text = text.replace("\n", " ").replace("\t", " ").strip()

    # 3. Extract after "Answer:"
    match = ANSWER_PATTERN.search(text)
    if match:
        answer = match.group(1).strip()
    else:
        # Fallback: use entire text if Answer: missing
        answer = text

    # 4. Take only the first sentence / line
    answer = answer.split(" |")[0].split("Frame")[0].strip()

    return answer




def process_openended_answer(solutions):
    # print("Lenght of solutions: ------ ", len(solutions))
    # print('First solution ------ ', solutions[0], ' ------ ')

    normalizer = VQANormalizer()
    processed_solutions = []

    for sol in solutions:
        # Step 1: extract answer
        raw_answer = extract_answer_openended(sol)

        # Step 2: normalize answer
        normalized = normalizer.normalize(raw_answer)

        processed_solutions.append(normalized)

    # print('Normalized first solution ------ ', processed_solutions[0], ' ------ ')

    return processed_solutions

def test_time_train_metrics(
    solutions: List[str],
    ground_truth: List[str],
    task="math", extra_info=None, gt_reward=False, majority_reward=False):
    # breakpoint()
    assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"

    # assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"

    ground_truth = ground_truth[0]
    
    # model_answers = process_openended_answer(solutions)
    # exit()
    # print("Solutions:", solutions)
    # print("Model Answers:", model_answers)
    # exit()


    model_answers = auto_extract(task, solutions, extra_info=extra_info) 
    if task == "openended":  # vote on groups of fuzzy-equal answers (see openended.py)
        model_answers = canonicalize_answers(model_answers)
    # print(model_answers)
    counter = Counter(model_answers)
    if task == "openended":  # a rollout without an answer gets no vote and no reward
        counter.pop("", None)
        if not counter:
            counter = Counter({"": 0})
    total = len(model_answers)
    reward_p = [counter[ans] / total for ans in model_answers] # fraction of times each answer appears

    entropy = 0.0
    for count in counter.values():
        probability = count / total
        if probability > 0:  # Avoid log(0)
            entropy -= probability * math.log(probability)
    
    if total > 1:
        max_entropy = math.log(len(counter))  # Max entropy for this many unique answers
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    else:
        normalized_entropy = 0.0
    
    # For ground truth as the answer -- use "rewards" (output of auto_verify) for the final reward
    use_ground_truth = False
    if use_ground_truth:
        # BASELINE: Use actual ground truth
        estimated_label = ground_truth
        majority_count = counter.get(ground_truth, 0)  # Count how many match GT
    else:
        estimated_label, majority_count = counter.most_common(1)[0] #for most common answer

    hit_rate = 1.0 if auto_verify(task, [estimated_label], [ground_truth], extra_info=extra_info)[0][0] else 0.0
    majority_ratio = majority_count / len(solutions)

    rewards, _ = auto_verify(task, solutions, [estimated_label] * len(solutions), extra_info=extra_info) 
    # not being used


    true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)
    
    new_alpha = 0.75 #weight for entropy penalty - original setting
    # new_alpha = 0.5 #weight penalty for higher option count dataset -- no entropy
   
    rewards_en = [(r*1) - (new_alpha * normalized_entropy) for r in reward_p] # for frequency+entropy reward
    
    # rewards_en = [1 if ans.lower() == estimated_label.lower() else 0 for ans in model_answers] #for hard voting

    # rewards_en = [random.randint(0, 1) for _ in model_answers] # for random rewards random baseline

    # oracle ablation: 1 if the rollout is actually correct, else 0 (no voting, no entropy term)
    if gt_reward:
        rewards_en = [float(r) for r in true_rewards]
    # TTRL baseline (PRIME-RL/TTRL): 0/1 reward, 1 if the rollout's answer matches the majority-voted label
    # (no frequency weighting, no entropy term); default = TTRV frequency + entropy reward above
    elif majority_reward:
        rewards_en = [float(r) for r in rewards]

    print("Rewards EN:", rewards_en)
    # exit()
    rewards_hit_rate = 0
    for reward, true_reward in zip(rewards, true_rewards):
        if reward == true_reward:
            rewards_hit_rate += 1
    rewards_hit_rate = rewards_hit_rate / len(rewards)

    assert len(rewards) == len(solutions), f"{len(rewards)} vs {len(solutions)}"

    ttrl_metrics = {
        "label_accuracy": hit_rate,
        "reward_accuracy": rewards_hit_rate,
        "majority_ratio": majority_ratio,
        "ground_truth_ratio": sum(true_rewards) / len(true_rewards),
        "majority_voting_reward": sum(rewards) / len(rewards),
        f"pass@{len(solutions)}": 1.0 if sum(true_rewards) >= 1 else 0.0,
    }

    
    return rewards_en, ttrl_metrics

def post_test_time_train_metrics(
    solutions: List[str],
    ground_truth: List[str],
    pred_rewards: List,
    task="math", extra_info=None):
    assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"
    assert len(solutions) == len(pred_rewards), f"{len(solutions)} vs {len(pred_rewards)}"
    assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"
    ground_truth = ground_truth[0]

    model_answers = auto_extract(task, solutions, extra_info=extra_info)

    # counter = Counter(model_answers)
    
    # true_label_ratio = counter.get(ground_truth, 0) / len(solutions)

    true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)

    # Compare pred_rewards with true_rewards to calculate reward hit rate
    rewards_hit_rate = sum(
        1 if pred == true else 0 for pred, true in zip(pred_rewards, true_rewards)
    ) / len(pred_rewards)



    post_ttrl_metrics = {
        "post_reward_accuracy": rewards_hit_rate,
        "post_ground_truth_ratio": sum(true_rewards) / len(true_rewards),
        f"post_pass@{len(solutions)}": 1.0 if sum(true_rewards) > 0 else 0.0,
    }
    return post_ttrl_metrics




# For removing the soft voting: not original implementation


# from collections import Counter
# from typing import List
# import math
# from verl.utils.reward_score.ttrl.auto_extract import auto_extract
# from verl.utils.reward_score.ttrl.auto_verify import auto_verify
# from collections import defaultdict


# def test_time_train_metrics(
#     solutions: List[str],
#     ground_truth: List[str],
#     task="math", extra_info=None):
    
#     assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"
#     assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"
#     ground_truth = ground_truth[0]

#     model_answers = auto_extract(task, solutions, extra_info=extra_info)
#     counter = Counter(model_answers)
#     total = len(model_answers)
    
#     # ============================================================
#     # REMOVE SOFT VOTING: Delete probability-based reward calculation
#     # ============================================================
#     # OLD (Soft Voting - Equation 4 from paper):
#     # reward_p = [counter[ans] / total for ans in model_answers]  # p(ỹm)
#     # rewards_en = [(r*1) - (new_alpha * normalized_entropy) for r in reward_p]
    
#     # ============================================================
#     # NEW (Hard Voting - Best-of-N like original TTRL):
#     # ============================================================
    
#     # Step 1: Get majority vote (most common answer)
#     use_ground_truth = False
#     if use_ground_truth:
#         estimated_label = ground_truth
#         majority_count = counter.get(ground_truth, 0)
#     else:
#         estimated_label, majority_count = counter.most_common(1)[0]  # Hard decision

#     # Step 2: Calculate metrics
#     hit_rate = 1.0 if auto_verify(task, [estimated_label], [ground_truth], extra_info=extra_info)[0][0] else 0.0
#     majority_ratio = majority_count / len(solutions)
    
#     # Step 3: Assign BINARY rewards based on majority vote
#     # Give reward=1.0 if answer matches majority, reward=0.0 otherwise
#     rewards, _ = auto_verify(task, solutions, [estimated_label] * len(solutions), extra_info=extra_info)
#     true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)
    
#     # Step 4: Use HARD binary rewards (no soft probabilities)
#     rewards_en = [float(r) for r in rewards]  # Binary: 1.0 or 0.0

#     # Calculate reward accuracy
#     rewards_hit_rate = 0
#     for reward, true_reward in zip(rewards, true_rewards):
#         if reward == true_reward:
#             rewards_hit_rate += 1
#     rewards_hit_rate = rewards_hit_rate / len(rewards)

#     assert len(rewards_en) == len(solutions), f"{len(rewards_en)} vs {len(solutions)}"

#     ttrl_metrics = {
#         "label_accuracy": hit_rate,
#         "reward_accuracy": rewards_hit_rate,
#         "majority_ratio": majority_ratio,
#         "ground_truth_ratio": sum(true_rewards) / len(true_rewards),
#         "majority_voting_reward": sum(rewards) / len(rewards),
#         f"pass@{len(solutions)}": 1.0 if sum(true_rewards) >= 1 else 0.0,
#     }
#     return rewards_en, ttrl_metrics


# def post_test_time_train_metrics(
#     solutions: List[str],
#     ground_truth: List[str],
#     pred_rewards: List,
#     task="math", extra_info=None):
#     # Keep this function unchanged
#     assert len(solutions) == len(ground_truth), f"{len(solutions)} vs {len(ground_truth)}"
#     assert len(solutions) == len(pred_rewards), f"{len(solutions)} vs {len(pred_rewards)}"
#     assert len(set(ground_truth)) == 1, f"Ground truth is not unique: {ground_truth}"
#     ground_truth = ground_truth[0]

#     model_answers = auto_extract(task, solutions, extra_info=extra_info)
#     true_rewards, _ = auto_verify(task, solutions, [ground_truth] * len(solutions), extra_info=extra_info)

#     rewards_hit_rate = sum(
#         1 if pred == true else 0 for pred, true in zip(pred_rewards, true_rewards)
#     ) / len(pred_rewards)

#     post_ttrl_metrics = {
#         "post_reward_accuracy": rewards_hit_rate,
#         "post_ground_truth_ratio": sum(true_rewards) / len(true_rewards),
#         f"post_pass@{len(solutions)}": 1.0 if sum(true_rewards) > 0 else 0.0,
#     }
#     return post_ttrl_metrics