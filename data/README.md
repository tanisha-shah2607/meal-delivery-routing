# data/

Not committed (git-ignored); recreate it with:

```bash
git clone https://github.com/grubhub/mdrplib.git data/mdrplib   # instances and the official evaluator
python -m mdrp.mdrp_chunks                                       # data/chunks/: test chunks (5, 10, 20 orders) and generator pools
python -m scripts.attention_states                               # data/chunks/states_*.json: courier states for training
```

- `mdrplib/public_instances/<instance>/`: the Grubhub MDRP instances
- `mdrplib/MDRP_code/`: the official evaluator, used for every solution
- `chunks/`: generated benchmark chunks and training data
