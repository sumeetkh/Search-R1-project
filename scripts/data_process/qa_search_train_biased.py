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
Preprocess the QA dataset with biased sampling ratios.

Example usage:
  python scripts/data_process/qa_search_train_biased.py \
    --local_dir ./data/hotpotqa_biased \
    --data_sources hotpotqa,nq \
    --ratios 0.9,0.1 \
    --total_samples 10000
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
    parser.add_argument('--total_samples', type=int, default=100000,
                        help='Total number of training samples (HotpotQA has ~90k, NQ has ~79k)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    random.seed(args.seed)

    data_sources = args.data_sources.split(',')
    ratios = [float(r) for r in args.ratios.split(',')]

    assert len(data_sources) == len(ratios), "Number of data sources must match number of ratios"
    assert abs(sum(ratios) - 1.0) < 0.01, f"Ratios must sum to 1.0, got {sum(ratios)}"

    # Calculate samples per dataset
    samples_per_dataset = {ds: int(args.total_samples * r) for ds, r in zip(data_sources, ratios)}

    print(f"Sampling configuration:")
    print(f"  Total samples: {args.total_samples}")
    for ds, count in samples_per_dataset.items():
        print(f"  {ds}: {count} samples ({samples_per_dataset[ds]/args.total_samples*100:.1f}%)")

    all_dataset = []

    for data_source in data_sources:
        n_samples = samples_per_dataset[data_source]

        print(f"\nLoading {data_source} from HuggingFace...")
        dataset = datasets.load_dataset('RUC-NLPIR/FlashRAG_datasets', data_source)
        train_dataset = dataset['train']

        print(f"  Full dataset size: {len(train_dataset)}")

        # Sample if we need fewer than available
        if n_samples < len(train_dataset):
            indices = random.sample(range(len(train_dataset)), n_samples)
            train_dataset = train_dataset.select(indices)
        elif n_samples > len(train_dataset):
            print(f"  INFO: Requested {n_samples} but only {len(train_dataset)} available.")
            print(f"  Using all {len(train_dataset)} samples (ratio will be approximate).")

        print(f"  Using {len(train_dataset)} samples")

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

        train_dataset = train_dataset.map(function=make_map_fn('train', data_source), with_indices=True)
        all_dataset.append(train_dataset)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    os.makedirs(local_dir, exist_ok=True)

    all_train_dataset = datasets.concatenate_datasets(all_dataset)

    # Shuffle the combined dataset
    all_train_dataset = all_train_dataset.shuffle(seed=args.seed)

    print(f"\nFinal dataset size: {len(all_train_dataset)}")

    # Print data source distribution
    source_counts = {}
    for item in all_train_dataset:
        src = item['data_source']
        source_counts[src] = source_counts.get(src, 0) + 1

    print("Data source distribution:")
    for src, count in source_counts.items():
        print(f"  {src}: {count} ({count/len(all_train_dataset)*100:.1f}%)")

    output_path = os.path.join(local_dir, 'train.parquet')
    all_train_dataset.to_parquet(output_path)
    print(f"\nSaved to: {output_path}")

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
