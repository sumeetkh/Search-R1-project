# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the QA test dataset with biased sampling ratios.

Example usage:
  python scripts/data_process/qa_search_test_biased.py \
    --local_dir ./data/hotpotqa_biased \
    --data_sources hotpotqa,nq \
    --ratios 0.9,0.1 \
    --total_samples 1000
"""

import re
import os
import datasets
import random

from verl.utils.hdfs_io import copy, makedirs
import argparse


def make_prefix(dp, template_type):
    question = dp['question']

    if template_type == 'base':
        prefix = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    else:
        raise NotImplementedError
    return prefix


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/hotpotqa_biased')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--template_type', type=str, default='base')
    parser.add_argument('--data_sources', default='hotpotqa,nq',
                        help='Comma-separated dataset names')
    parser.add_argument('--ratios', default='0.9,0.1',
                        help='Comma-separated sampling ratios (must sum to 1.0)')
    parser.add_argument('--total_samples', type=int, default=1000,
                        help='Total number of test samples')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    random.seed(args.seed)

    data_sources = args.data_sources.split(',')
    ratios = [float(r) for r in args.ratios.split(',')]

    assert len(data_sources) == len(ratios), "Number of data sources must match number of ratios"
    assert abs(sum(ratios) - 1.0) < 0.01, f"Ratios must sum to 1.0, got {sum(ratios)}"

    samples_per_dataset = {ds: int(args.total_samples * r) for ds, r in zip(data_sources, ratios)}

    print(f"Test sampling configuration:")
    print(f"  Total samples: {args.total_samples}")
    for ds, count in samples_per_dataset.items():
        print(f"  {ds}: {count} samples ({samples_per_dataset[ds]/args.total_samples*100:.1f}%)")

    all_dataset = []

    for data_source in data_sources:
        n_samples = samples_per_dataset[data_source]

        print(f"\nLoading {data_source} from HuggingFace...")
        dataset = datasets.load_dataset('RUC-NLPIR/FlashRAG_datasets', data_source)

        # Use test split if available, otherwise dev, otherwise train
        if 'test' in dataset:
            print(f'  Using the {data_source} test split...')
            test_dataset = dataset['test']
        elif 'dev' in dataset:
            print(f'  Using the {data_source} dev split...')
            test_dataset = dataset['dev']
        else:
            print(f'  Using the {data_source} train split...')
            test_dataset = dataset['train']

        print(f"  Full dataset size: {len(test_dataset)}")

        # Sample if we need fewer than available
        if n_samples < len(test_dataset):
            indices = random.sample(range(len(test_dataset)), n_samples)
            test_dataset = test_dataset.select(indices)
        elif n_samples > len(test_dataset):
            print(f"  WARNING: Requested {n_samples} but only {len(test_dataset)} available. Using all.")
            n_samples = len(test_dataset)

        print(f"  Using {len(test_dataset)} samples")

        def make_map_fn(split, source):
            def process_fn(example, idx):
                example['question'] = example['question'].strip()
                if example['question'][-1] != '?':
                    example['question'] += '?'
                question = make_prefix(example, template_type=args.template_type)
                solution = {
                    "target": example['golden_answers'],
                }

                data = {
                    "data_source": source,
                    "prompt": [{
                        "role": "user",
                        "content": question,
                    }],
                    "ability": "fact-reasoning",
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": solution
                    },
                    "extra_info": {
                        'split': split,
                        'index': idx,
                    }
                }
                return data
            return process_fn

        test_dataset = test_dataset.map(function=make_map_fn('test', data_source), with_indices=True)
        all_dataset.append(test_dataset)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    os.makedirs(local_dir, exist_ok=True)

    all_test_dataset = datasets.concatenate_datasets(all_dataset)
    all_test_dataset = all_test_dataset.shuffle(seed=args.seed)

    print(f"\nFinal test dataset size: {len(all_test_dataset)}")

    source_counts = {}
    for item in all_test_dataset:
        src = item['data_source']
        source_counts[src] = source_counts.get(src, 0) + 1

    print("Data source distribution:")
    for src, count in source_counts.items():
        print(f"  {src}: {count} ({count/len(all_test_dataset)*100:.1f}%)")

    output_path = os.path.join(local_dir, 'test.parquet')
    all_test_dataset.to_parquet(output_path)
    print(f"\nSaved to: {output_path}")

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
