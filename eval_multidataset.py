import transformers
import torch
import re
import requests
from datasets import load_dataset
from collections import defaultdict
import json
import time

# ============ CONFIG ============
# Change this to your checkpoint
MODEL_ID = "verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-em/actor/global_step_75"
# MODEL_ID = "Qwen/Qwen2.5-3B"  # Uncomment to test base model

SAMPLES_PER_DATASET = 100
MAX_TURNS = 4
RETRIEVER_URL = "http://127.0.0.1:8000/retrieve"

# Datasets to evaluate
DATASETS = {
    'musique': {'name': 'musique', 'split': 'dev', 'type': 'multi-hop (2-4 hop)'},
    'hotpotqa': {'name': 'hotpotqa', 'split': 'dev', 'type': 'multi-hop (2 hop)'},
    'nq': {'name': 'nq', 'split': 'test', 'type': 'single-hop'},
}
# ================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
print(f"Loading model: {MODEL_ID}")
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
model = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
print("Model loaded!\n")

# EOS tokens
if 'llama' in MODEL_ID.lower():
    curr_eos = [128001, 128009]
elif 'qwen' in MODEL_ID.lower():
    curr_eos = [151645, 151643]
else:
    curr_eos = [tokenizer.eos_token_id]

curr_search_template = '\n\n{output_text}<information>{search_results}</information>\n\n'

# Stopping criteria
class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        self.target_ids = [tokenizer.encode(seq, add_special_tokens=False) for seq in target_sequences]
        self.target_lengths = [len(ids) for ids in self.target_ids]

    def __call__(self, input_ids, scores, **kwargs):
        for i, target in enumerate(self.target_ids):
            target_tensor = torch.as_tensor(target, device=input_ids.device)
            if input_ids.shape[1] >= self.target_lengths[i]:
                if torch.equal(input_ids[0, -self.target_lengths[i]:], target_tensor):
                    return True
        return False

target_sequences = ["</search>", " </search>", "</search>\n", "</answer>", " </answer>"]
stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(target_sequences, tokenizer)])

def get_query(text):
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    return matches[-1] if matches else None

def get_answer(text):
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    matches = pattern.findall(text)
    return matches[-1].strip() if matches else None

def search(query: str):
    try:
        payload = {"queries": [query], "topk": 3, "return_scores": True}
        results = requests.post(RETRIEVER_URL, json=payload, timeout=10).json()['result']

        format_reference = ''
        for idx, doc_item in enumerate(results[0]):
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        return format_reference
    except Exception as e:
        return f"[Search failed: {e}]"

def make_prompt(question):
    prompt = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    return prompt

def run_inference(question):
    """Run inference with search loop. Returns (trace, num_searches, search_queries)"""
    prompt = make_prompt(question)

    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False
        )

    full_trace = prompt
    num_searches = 0
    search_queries = []

    for turn in range(MAX_TURNS):
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        attention_mask = torch.ones_like(input_ids)

        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=512,
            stopping_criteria=stopping_criteria,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
            temperature=None,
        )

        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        if outputs[0][-1].item() in curr_eos or '</answer>' in output_text:
            full_trace += output_text
            break

        tmp_query = get_query(output_text)
        if tmp_query:
            num_searches += 1
            search_queries.append(tmp_query)
            search_results = search(tmp_query)
            search_text = curr_search_template.format(output_text=output_text, search_results=search_results)
            prompt += search_text
            full_trace += search_text
        else:
            full_trace += output_text
            break

    return full_trace, num_searches, search_queries

def check_answer(predicted, ground_truth):
    """Simple exact match check with normalization"""
    if not predicted:
        return False
    predicted_norm = predicted.lower().strip()
    for gt in ground_truth:
        gt_norm = gt.lower().strip()
        if gt_norm in predicted_norm or predicted_norm in gt_norm:
            return True
    return False

def print_sample(i, total, dataset_name, question, ground_truth, trace, num_searches, search_queries, predicted, is_correct):
    """Print a single sample result"""
    print(f"\n{'─'*80}")
    print(f"[{dataset_name.upper()}] Sample {i+1}/{total}")
    print(f"{'─'*80}")
    print(f"Question: {question[:100]}{'...' if len(question) > 100 else ''}")
    print(f"Ground Truth: {ground_truth}")
    print(f"Predicted: {predicted}")
    print(f"Searches: {num_searches} | Queries: {search_queries}")
    print(f"Result: {'✅ CORRECT' if is_correct else '❌ INCORRECT'}")

def print_dataset_summary(dataset_name, dataset_type, results):
    """Print summary for a single dataset"""
    correct = sum(1 for r in results if r['correct'])
    total = len(results)
    total_searches = sum(r['num_searches'] for r in results)
    search_counts = [r['num_searches'] for r in results]

    print(f"\n{'='*80}")
    print(f"📊 {dataset_name.upper()} ({dataset_type})")
    print(f"{'='*80}")

    print(f"\n   Accuracy: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"\n   Search Stats:")
    print(f"      Total searches: {total_searches}")
    print(f"      Avg per question: {total_searches/total:.2f}")
    print(f"      Min: {min(search_counts)}, Max: {max(search_counts)}")

    print(f"\n   Search Distribution:")
    for i in range(MAX_TURNS + 1):
        count = sum(1 for r in results if r['num_searches'] == i)
        if count > 0:
            bar = '█' * (count // 2) if count > 1 else '▌'
            print(f"      {i} searches: {count:3d} ({count/total*100:5.1f}%) {bar}")

    print(f"\n   Accuracy by Searches:")
    for i in range(MAX_TURNS + 1):
        samples = [r for r in results if r['num_searches'] == i]
        if samples:
            correct_i = sum(1 for r in samples if r['correct'])
            print(f"      {i} searches: {correct_i}/{len(samples)} = {correct_i/len(samples)*100:.1f}%")

def print_final_summary(all_results):
    """Print overall summary across all datasets"""
    print(f"\n{'='*80}")
    print(f"{'='*80}")
    print(f"                         FINAL SUMMARY")
    print(f"{'='*80}")
    print(f"{'='*80}")

    print(f"\n{'Dataset':<15} {'Type':<20} {'Accuracy':<15} {'Avg Searches':<15}")
    print(f"{'-'*65}")

    total_correct = 0
    total_samples = 0
    total_searches = 0

    for dataset_name, results in all_results.items():
        dataset_type = DATASETS[dataset_name]['type']
        correct = sum(1 for r in results if r['correct'])
        total = len(results)
        searches = sum(r['num_searches'] for r in results)

        total_correct += correct
        total_samples += total
        total_searches += searches

        acc_str = f"{correct}/{total} ({correct/total*100:.1f}%)"
        avg_search = f"{searches/total:.2f}"

        print(f"{dataset_name:<15} {dataset_type:<20} {acc_str:<15} {avg_search:<15}")

    print(f"{'-'*65}")
    overall_acc = f"{total_correct}/{total_samples} ({total_correct/total_samples*100:.1f}%)"
    overall_search = f"{total_searches/total_samples:.2f}"
    print(f"{'OVERALL':<15} {'':<20} {overall_acc:<15} {overall_search:<15}")

    # Performance by hop type
    print(f"\n📈 Performance by Question Type:")

    single_hop = all_results.get('nq', [])
    multi_hop = all_results.get('hotpotqa', []) + all_results.get('musique', [])

    if single_hop:
        sh_correct = sum(1 for r in single_hop if r['correct'])
        print(f"   Single-hop (NQ):     {sh_correct}/{len(single_hop)} = {sh_correct/len(single_hop)*100:.1f}%")

    if multi_hop:
        mh_correct = sum(1 for r in multi_hop if r['correct'])
        print(f"   Multi-hop (HP+MQ):   {mh_correct}/{len(multi_hop)} = {mh_correct/len(multi_hop)*100:.1f}%")

# ============ MAIN ============
print("\n" + "="*80)
print("              MULTI-DATASET EVALUATION")
print(f"              Model: {MODEL_ID.split('/')[-1]}")
print(f"              Samples per dataset: {SAMPLES_PER_DATASET}")
print("="*80)

all_results = {}

for dataset_key, dataset_info in DATASETS.items():
    print(f"\n\n{'#'*80}")
    print(f"# Loading {dataset_key.upper()} dataset...")
    print(f"{'#'*80}")

    try:
        ds = load_dataset('RUC-NLPIR/FlashRAG_datasets', dataset_info['name'], split=dataset_info['split'])
        print(f"Loaded {len(ds)} samples, using first {SAMPLES_PER_DATASET}")
    except Exception as e:
        print(f"Failed to load {dataset_key}: {e}")
        continue

    results = []
    start_time = time.time()

    for i in range(min(SAMPLES_PER_DATASET, len(ds))):
        sample = ds[i]
        question = sample['question']
        ground_truth = sample['golden_answers']

        trace, num_searches, search_queries = run_inference(question)
        predicted = get_answer(trace)
        is_correct = check_answer(predicted, ground_truth)

        results.append({
            'question': question,
            'ground_truth': ground_truth,
            'predicted': predicted,
            'correct': is_correct,
            'num_searches': num_searches,
            'search_queries': search_queries,
            'trace': trace
        })

        # Print progress every 10 samples
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            correct_so_far = sum(1 for r in results if r['correct'])
            print(f"   [{dataset_key}] {i+1}/{SAMPLES_PER_DATASET} done | "
                  f"Acc: {correct_so_far}/{i+1} ({correct_so_far/(i+1)*100:.1f}%) | "
                  f"Time: {elapsed:.1f}s")

    all_results[dataset_key] = results
    print_dataset_summary(dataset_key, dataset_info['type'], results)

# Final summary
print_final_summary(all_results)

# Save detailed results to JSON
output_file = f"eval_results_{MODEL_ID.split('/')[-1]}.json"
with open(output_file, 'w') as f:
    # Remove traces for smaller file size (optional)
    save_results = {
        k: [{key: val for key, val in r.items() if key != 'trace'} for r in v]
        for k, v in all_results.items()
    }
    json.dump(save_results, f, indent=2)
print(f"\n💾 Detailed results saved to: {output_file}")
