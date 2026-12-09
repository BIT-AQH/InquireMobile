# Data

The training and evaluation datasets for InquireMobile are hosted on Hugging
Face rather than in this repository:

**<https://huggingface.co/datasets/PG23/InquireMobile>**

## Download

```bash
pip install -U huggingface_hub
bash data/download.sh               # JSONL files + screenshots
bash data/download.sh --no-images   # JSONL files only
```

The dataset is placed under `data/InquireMobile/`:

```
data/InquireMobile/
├── data/
│   ├── tasks_en.jsonl                 # InquireBench evaluation tasks (en, 95 tasks, with `env` field)
│   ├── tasks_zh.jsonl                 # InquireBench evaluation tasks (zh, 95 tasks, with `env` field)
│   ├── interactive_sft.jsonl          # stage-1 SFT trajectories (3,975 rows)
│   ├── interactive_grpo_401408.jsonl  # stage-2 GRPO / RLVR trajectories (5,975 rows)
│   └── instructions.jsonl             # raw instruction pool (449 rows)
└── images/                            # screenshots referenced by the JSONL files
    ├── trajectory/                    # 5,975 trajectory screenshots
    └── instruction/                   # 72 instruction screenshots
```

Each task in `tasks_en.jsonl` and `tasks_zh.jsonl` carries an `"env"` field
(`"physical_device"` or `"simulator"`) indicating its target execution environment;
pass `--env` to `evaluation/eval.py` to evaluate a single environment subset.

Image paths inside the JSONL files (e.g. `img_list` / `images`) are relative to
`data/InquireMobile/`; pass this directory as `--data_root` to the training
script.

See the dataset card on Hugging Face for the full file list and field schemas.

## License

The data is licensed under [CC BY 4.0](../LICENSE-DATA).
