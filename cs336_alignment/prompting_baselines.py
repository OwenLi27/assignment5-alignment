import json
import os
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

from enum import Enum


class EvaluationCategory(Enum):
    INCORRECT_FORMAT = "incorrect_format"
    CORRECT_FORMAT_AND_INCORRECT_ANSWER = "correct_format_and_incorrect_answer"
    CORRECT_FORMAT_AND_CORRECT_ANSWER = "correct_format_and_correct_answer"


def load_test_data(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            original_data = json.loads(line)
            answer = original_data["answer"]
            entry = {
                "question": original_data["question"],
                "answer": answer.split("####")[0].strip(),
                "ground_truth": answer.split("####")[1].strip(),
            }
            data.append(entry)
    return data


def evaluate_responses(prompts, responses, ground_truthes, reward_fn, output_file_path):
    if not (len(prompts) == len(responses) == len(ground_truthes)):
        raise ValueError(
            "The lengths of prompts, responses, and ground_truthes must be the same."
        )
    results = []
    for index, (prompt, response, ground_truth) in enumerate(
        zip(prompts, responses, ground_truthes)
    ):
        result = reward_fn(response, ground_truth)
        category = None
        if result["format_reward"] == 0:
            category = EvaluationCategory.INCORRECT_FORMAT
        elif result["answer_reward"] == 0:
            category = EvaluationCategory.CORRECT_FORMAT_AND_INCORRECT_ANSWER
        else:
            category = EvaluationCategory.CORRECT_FORMAT_AND_CORRECT_ANSWER

        results.append(
            {
                "index": index,
                "prompt": prompt,
                "response": response,
                "ground_truth": ground_truth,
                "format_reward": result["format_reward"],
                "answer_reward": result["answer_reward"],
                "reward": result["reward"],
                "category": category.value,
            }
        )
    dir_path = os.path.dirname(output_file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    with open(output_file_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    incorrect_format_count = sum(
        1 for r in results if r["category"] == EvaluationCategory.INCORRECT_FORMAT.value
    )
    correct_format_and_incorrect_response_count = sum(
        1
        for r in results
        if r["category"] == EvaluationCategory.CORRECT_FORMAT_AND_INCORRECT_ANSWER.value
    )
    correct_format_and_correct_response_count = sum(
        1
        for r in results
        if r["category"] == EvaluationCategory.CORRECT_FORMAT_AND_CORRECT_ANSWER.value
    )
    output = {
        "total": len(results),
        "incorrect_format": incorrect_format_count,
        "correct_format_and_incorrect_answer": correct_format_and_incorrect_response_count,
        "correct_format_and_correct_answer": correct_format_and_correct_response_count,
        "accuracy": correct_format_and_correct_response_count / len(results)
        if results
        else 0,
    }
    print(output)
    return output


if __name__ == "__main__":
    gsm8k_test_data = load_test_data("data/gsm8k/test.jsonl")
    with open("cs336_alignment/prompts/question_only.prompt", "r") as f:
        question_only_template = f.read().replace("\\\\", "\\")
    with open("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt", "r") as f:
        r1_zero_three_shot_template = f.read()
    with open("cs336_alignment/prompts/r1_zero.prompt", "r") as f:
        r1_zero_prompt_template = f.read()
    question_only_prompts = []
    r1_zero_three_shot_prompts = []
    r1_zero_prompts = []
    ground_truthes = []
    for entry in gsm8k_test_data:
        question = entry["question"]
        question_only = question_only_template.format(question=question)
        r1_zero_three_shot = r1_zero_three_shot_template.format(question=question)
        r1_zero = r1_zero_prompt_template.format(question=question)
        question_only_prompts.append(question_only)
        r1_zero_three_shot_prompts.append(r1_zero_three_shot)
        r1_zero_prompts.append(r1_zero)
        ground_truthes.append(entry["ground_truth"])
    model_server = VLLMServer(model_id="allenai/OLMo-2-0425-1B")
    model_server.start()
    temperature = 1.0
    n = 1
    max_length = 512
    seed = 336
    question_only_responses = model_server.generate_completions(
        prompts=question_only_prompts,
        sampling_params={
            "temperature": temperature,
            "n": n,
            "max_tokens": max_length,
            "seed": seed,
        },
    )
    r1_zero_three_shot_responses = model_server.generate_completions(
        prompts=r1_zero_three_shot_prompts,
        sampling_params={
            "temperature": temperature,
            "n": n,
            "max_tokens": max_length,
            "seed": seed,
            "stop": ["</answer>"],
            "include_stop_str_in_output": True,
        },
    )
    r1_zero_responses = model_server.generate_completions(
        prompts=r1_zero_prompts,
        sampling_params={
            "temperature": temperature,
            "n": n,
            "max_tokens": max_length,
            "seed": seed,
            "stop": ["</answer>"],
            "include_stop_str_in_output": True,
        },
    )
    question_only_results = evaluate_responses(
        prompts=question_only_prompts,
        responses=[r.text for r in question_only_responses],
        ground_truthes=ground_truthes,
        reward_fn=question_only_reward_fn,
        output_file_path="question_only_results.jsonl",
    )
    r1_zero_three_shot_results = evaluate_responses(
        prompts=r1_zero_three_shot_prompts,
        responses=[r.text for r in r1_zero_three_shot_responses],
        ground_truthes=ground_truthes,
        reward_fn=r1_zero_reward_fn,
        output_file_path="r1_zero_three_shot_results.jsonl",
    )
    r1_zero_results = evaluate_responses(
        prompts=r1_zero_prompts,
        responses=[r.text for r in r1_zero_responses],
        ground_truthes=ground_truthes,
        reward_fn=r1_zero_reward_fn,
        output_file_path="r1_zero_results.jsonl",
    )
    model_server.stop()
