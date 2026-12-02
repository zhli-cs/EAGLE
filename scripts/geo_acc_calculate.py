import argparse
import json
import re
import os

def extract_choice(q, answer, i):
    """
    从文本中提取单选题的答案 (A-D)
    特点：固定短语大小写不敏感，但选项字母严格区分大小写（仅匹配大写A-D）
    """
    
    # Pattern 1: 匹配 "Answer: A" 或 "answer:A"
    # (?i) 仅作用于 Answer:\s*，后面的 ([A-D]) 严格匹配大写
    match = re.search(r"(?i)Answer:\s*([A-D])", answer)
    if match:
        return match.group(1)

    # Pattern 2: 匹配 "the correct answer is option A"
    match = re.search(r"(?i)the correct answer is option ([A-D])", answer)
    if match:
        return match.group(1)

    # Pattern 3: 匹配 "the answer is option A"
    match = re.search(r"(?i)the answer is option ([A-D])", answer)
    if match:
        return match.group(1)

    # Pattern 4: 匹配 "the answer is (A)" 或 "the answer is A"
    # (?:option )? 表示 "option " 是可选的
    # \.? 表示答案后面可能跟着一个句号等标点
    match = re.search(r"(?i)the answer is (?:option )?\(?([A-D])\)?\.?", answer)
    if match:
        return match.group(1)

    # Pattern 5: 匹配 "option A is selected"
    match = re.search(r"(?i)option ([A-D]) is selected", answer)
    if match:
        return match.group(1)

    # Pattern 6: 启发式查找，从最后两句中寻找 "is A" 的格式
    sentences = answer.split(".")
    # 过滤掉因末尾句号产生的空字符串，并去除首尾空格
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 取最后两句（如果不足两句，则安全地取全部）
    last_sentences = sentences[-2:]
    
    for sentence in last_sentences:
        # (?i) 仅作用于 is，([A-D]) 严格匹配大写
        # \b 单词边界防止匹配到 "is Apple" 这种词
        match = re.search(r'(?i)is ([A-D])\b', sentence)
        if match:
            return match.group(1)

    # 如果所有模式都未匹配，返回 None
    return None

def calculate_accuracy(predictions_file, ground_truth_file):
    with open(predictions_file, "r") as f_pred, open(ground_truth_file, "r") as f_gt:
        predictions = [json.loads(line) for line in f_pred]
        predictions_ids = [item["question_id"] for item in predictions]
        questions = [item["prompt"] for item in predictions]
        predictions = [item["text"] for item in predictions]
        ground_truth = [json.loads(line) for line in f_gt]
        ground_truth_dict = {}
        for grd in ground_truth:
            ground_truth_dict.update({grd["question_id"] : grd["text"]})
        ground_truth = [ground_truth_dict[i] for i in predictions_ids]
        # Extract choices from predictions
        predicted_choices = [extract_choice(q, a, i) for i, (q, a) in enumerate(zip(questions, predictions))]
        none_num = len([x for x in predicted_choices if x is None])
        print(f"nones : {none_num}")

        # Calculate accuracy
        total = len(ground_truth)
        correct = 0
        correct_list, wrong_list = [], []
        for q, gt, pred_c, pred in zip(questions, ground_truth, predicted_choices, predictions):
            if pred_c == gt:
                correct+=1
                correct_list.append({"question": q, "pred": pred})
            else:
                wrong_list.append({"question": q, "pred": pred, "gt": gt})
        accuracy = correct / total * 100
        if args.save_correct_wrong:
            correct_file, wrong_file = os.path.splitext(predictions_file)[0]+"_correct.json", os.path.splitext(predictions_file)[0]+"_wrong.json"
            with open(correct_file, "w") as f:
                json.dump(correct_list, f)
            with open(wrong_file, "w") as f:
                json.dump(wrong_list, f)
        return accuracy

if __name__ == "__main__":
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="GeoQA accuracy from model_vqa.py outputs")
    parser.add_argument("--ground_truth_file", type=str,
                        default=os.path.join(repo_dir, "playground/data/test_answers.jsonl"))
    parser.add_argument("--predictions_file", type=str, required=True)
    parser.add_argument("--save_correct_wrong", action="store_true",
                        help="also dump <pred>_correct.json / <pred>_wrong.json")
    args = parser.parse_args()

    accuracy = calculate_accuracy(args.predictions_file, args.ground_truth_file)
    print(f"Accuracy: {accuracy:.2f}%")
