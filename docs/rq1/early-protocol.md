# 거래처 상태 복원 실험의 초기 학습 설정

## Protocol

Warehouse is the sole learner. The three letters in the partner combination refer to Retailer, Distributor and Manufacturer. B uses base-stock and S uses Sterman. The partners are sampled once per training episode and keep their policies over its 100 periods. The experiment uses the bundled discrete uniform demand, simulator defaults for initial inventory and lead times, and the original SRDQN order adjustment and reward shaping.

Mixed, matched and AM receive the same ten-period Warehouse history at execution. The capacity control uses the same two encoders as AM and updates them through the TD loss. AM updates the encoders through the reconstruction loss and blocks the TD gradient into them. Each encoder maps a 32-unit hidden layer to an 8-dimensional embedding. Each AM decoder uses a 16-unit hidden layer to predict its partner's pre-order net inventory, open orders and executed order quantity. Normalization is fitted once from training replay at the first update and stored with the checkpoint. The Oracle receives the real net inventory and open orders of both adjacent partners as additional history channels, sampled before their orders for that period. This is a privileged-information reference with the same training budget.

Each run uses the final 16 paths of the bundled training data for validation. It selects the checkpoint with the lowest validation cost, then evaluates the first 100 paths of the bundled test data once at that checkpoint. Test paths are shared across all combinations, models and seeds. Validation and test cases have equal weight across combinations. Costs sum holding and backlog charges at the four stages and divide by the actual number of periods. BBB and SSS fixed-partner runs use the same budget as the mixed study and provide implementation checks against the scenarios in the SRDQN paper. The reference paper uses a larger training budget. [SRDQN paper](https://arxiv.org/abs/1708.05924)

## Commands

Install the environment and extract demand data using [README.md](../../README.md). The Oracle pilot and full study runs use separate output directories.

```bash
for model in mixed oracle; do
    python -m beer_game.experiments.train --model "$model" --seed 4 --episodes 800 \
        --warmup 5000 --target-interval 1000 --validate-every 200 \
        --validation-paths 16 --validation-only --output "logs/rq1-pilot-$model"
done
```

The study uses 1,200 episodes per run, a 5,000-transition warmup, a 1,000-update target interval and training seeds 4, 5 and 6. The fixed-partner checks use seed 4. The following commands use `logs/rq1-complete/`, the default input to the follow-up analysis. Set `RQ1_EARLY_ROOT` to start a separate set of runs.

```bash
set -e
early_root="${RQ1_EARLY_ROOT:-logs/rq1-complete}"
for seed in 4 5 6; do
    for model in mixed matched am oracle; do
        python -m beer_game.experiments.train --model "$model" --seed "$seed" --episodes 1200 \
            --warmup 5000 --target-interval 1000 --validate-every 200 \
            --validation-paths 16 --test-paths 100 --output "$early_root/$model-mixed-$seed"
    done
done

for partners in BBB SSS; do
    python -m beer_game.experiments.train --model mixed --partners "$partners" --seed 4 \
        --episodes 1200 --warmup 5000 --target-interval 1000 --validate-every 200 \
        --validation-paths 16 --test-paths 100 --output "$early_root/mixed-$partners-4"
done

python -m beer_game.evaluation.replay "$early_root"/*-mixed-*
python -m beer_game.evaluation.summarize "$early_root"
python -m unittest discover -s tests
```
