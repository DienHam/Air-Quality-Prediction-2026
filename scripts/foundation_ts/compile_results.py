import pandas as pd, numpy as np

results = []
for model in ['b0','b1','timesfm3','chronos2','dlinear','patchtst','itransformer']:
    try:
        df = pd.read_csv(f'reports/foundation-ts/preds_{model}_test.csv')
        if len(df) == 0:
            results.append((model, 0, None, None, None))
            continue
        mae = np.mean(np.abs(df['y_true'] - df['y_pred']))
        rmse = np.sqrt(np.mean((df['y_true'] - df['y_pred'])**2))
        mae_b0 = np.mean(np.abs(df['y_true'] - df['b0']))
        skill = 1 - mae / mae_b0
        results.append((model, len(df), mae, rmse, skill))
    except Exception as e:
        results.append((model, 0, None, None, str(e)))

print(f"{'Model':<15} {'N':>5} {'MAE':>8} {'RMSE':>8} {'Skill':>8}")
print('-'*48)
for m, n, mae, rmse, skill in results:
    if mae is not None:
        print(f"{m:<15} {n:>5} {mae:>8.2f} {rmse:>8.2f} {skill:>8.3f}")
    else:
        print(f"{m:<15} {n:>5}     N/A      N/A      N/A")
