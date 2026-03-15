import transformers
import torch
import re
import requests
from datasets import load_dataset

# ============ CONFIG ============
# Change this to your checkpoint
#MODEL_ID = "verl_checkpoints/nq-search-r1-ppo-llama3.2-3b-em/actor/global_step_100"
MODEL_ID = "verl_checkpoints/nq-search-r1-ppo-qwen2.5-3b-em/actor/global_step_75"
# MODEL_ID = "meta-llama/Llama-3.2-3B"  # Uncomment to test base model

NUM_SAMPLES = 5
MAX_TURNS = 4
RETRIEVER_URL = "http://127.0.0.1:8000/retrieve"
# ================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load MuSiQue dataset
print("Loading MuSiQue dataset...")
ds = load_dataset('RUC-NLPIR/FlashRAG_datasets', 'musique', split='dev')
print(f"Loaded {len(ds)} samples")

# Load model
print(f"\nLoading model: {MODEL_ID}")
tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
model = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# EOS tokens (adjust for your model)
# Llama: [128001, 128009]
# Qwen: [151645, 151643]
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
            do_sample=False,  # Greedy for reproducibility
            temperature=None,
        )

        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        # Check if we hit EOS or </answer>
        if outputs[0][-1].item() in curr_eos or '</answer>' in output_text:
            full_trace += output_text
            break

        # Check for search query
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
    """Simple exact match check"""
    if not predicted:
        return False
    predicted_norm = predicted.lower().strip()
    for gt in ground_truth:
        if gt.lower().strip() in predicted_norm or predicted_norm in gt.lower().strip():
            return True
    return False

# ============ MAIN ============
print("\n" + "="*80)
print("MUSIQUE INFERENCE TEST")
print("="*80)

results = []

for i in range(NUM_SAMPLES):
    sample = ds[i]
    question = sample['question']
    ground_truth = sample['golden_answers']

    print(f"\n{'='*80}")
    print(f"SAMPLE {i+1}/{NUM_SAMPLES}")
    print(f"{'='*80}")
    print(f"\n📝 QUESTION: {question}")
    print(f"✅ GROUND TRUTH: {ground_truth}")
    print(f"\n{'─'*40}")
    print("🤖 MODEL TRACE:")
    print(f"{'─'*40}\n")

    trace, num_searches, search_queries = run_inference(question)

    # Print just the response part (not the prompt)
    response_start = trace.find("<|im_start|>assistant") if "<|im_start|>assistant" in trace else 0
    if response_start > 0:
        print(trace[response_start:])
    else:
        print(trace)

    # Extract and check answer
    predicted = get_answer(trace)
    is_correct = check_answer(predicted, ground_truth)

    print(f"\n{'─'*40}")
    print(f"🔍 NUM SEARCHES: {num_searches}")
    print(f"🔎 QUERIES: {search_queries}")
    print(f"📊 PREDICTED: {predicted}")
    print(f"{'✅ CORRECT' if is_correct else '❌ INCORRECT'}")

    results.append({
        'question': question,
        'ground_truth': ground_truth,
        'predicted': predicted,
        'correct': is_correct,
        'num_searches': num_searches,
        'search_queries': search_queries
    })

# Summary
print(f"\n{'='*80}")
print("SUMMARY")
print(f"{'='*80}")

correct = sum(1 for r in results if r['correct'])
total_searches = sum(r['num_searches'] for r in results)
search_counts = [r['num_searches'] for r in results]

print(f"\n📈 ACCURACY: {correct}/{NUM_SAMPLES} = {correct/NUM_SAMPLES*100:.1f}%")
print(f"\n🔍 SEARCH STATISTICS:")
print(f"   Total searches: {total_searches}")
print(f"   Avg searches per question: {total_searches/NUM_SAMPLES:.2f}")
print(f"   Min searches: {min(search_counts)}")
print(f"   Max searches: {max(search_counts)}")

# Distribution of search counts
print(f"\n📊 SEARCH DISTRIBUTION:")
for i in range(MAX_TURNS + 1):
    count = sum(1 for r in results if r['num_searches'] == i)
    bar = '█' * count
    print(f"   {i} searches: {count:3d} {bar}")

# Accuracy by number of searches
print(f"\n📊 ACCURACY BY NUM SEARCHES:")
for i in range(MAX_TURNS + 1):
    samples_with_i = [r for r in results if r['num_searches'] == i]
    if samples_with_i:
        correct_with_i = sum(1 for r in samples_with_i if r['correct'])
        print(f"   {i} searches: {correct_with_i}/{len(samples_with_i)} = {correct_with_i/len(samples_with_i)*100:.1f}%")
