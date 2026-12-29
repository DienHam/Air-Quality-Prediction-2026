# Bayesian Optimization — LSTM và GRU PM2.5

Báo cáo này tổng hợp hai study Optuna TPE (một study cho LSTM, một study cho GRU) trên dataset `data_test_v2`, chế độ `mixed_six`, chỉ dùng train/validation. Test không được nạp để tối ưu, chọn checkpoint hoặc chọn hyperparameter.

## Cấu hình và ngân sách

- Mỗi architecture: tối đa 10 trial BO mới, cộng các cấu hình cũ làm prior.
- Trial BO: tối đa 30 epoch, patience 6; final: tối đa 100 epoch, patience 15.
- Multi-seed: top 2 config x seeds 42, 43, 44.
- Seed BO: 42; các seed final: 42, 43, 44.
- Search space: hidden 32–128, layers 1–2, dropout 0–0.4, LR 1e-4–2e-3 (log), WD 1e-6–5e-3 (log), batch 32/64, seq 24–168, clip 0.25–2.0.
- Các giá trị 192 hidden / 3 layers / batch 128 bị loại do GPU 4GB và chi phí seq-len dài; đây là điều chỉnh tài nguyên, không phải khẳng định không cần thiết.

## Kết quả

### LSTM

- Số trial trong study: 35; trial BO mới: 10.
- Best valid MAE: 5.8402214050 (trial 0, source=prior); params: `{"batch_size": 64, "dropout": 0.0, "grad_clip_norm": 1.0, "hidden_dim": 64, "lr": 0.001, "num_layers": 2, "seq_len": 168, "weight_decay": 0.0001}`.

### GRU

- Số trial trong study: 35; trial BO mới: 10.
- Best valid MAE: 5.8048310280 (trial 31, source=bo); params: `{"batch_size": 64, "dropout": 0.0, "grad_clip_norm": 1.0, "hidden_dim": 64, "lr": 0.000400296299725562, "num_layers": 2, "seq_len": 168, "weight_decay": 5.608725073067591e-05}`.

## Multi-seed

| Model | Config | Seeds | Mean valid MAE | Std MAE | Mean valid RMSE |
|---|---|---:|---:|---:|---:|
| lstm | 1 | 3 | 5.949710 | 0.062846 | 8.134664 |
| lstm | 2 | 3 | 5.952546 | 0.035157 | 8.116089 |
| gru | 1 | 3 | 5.860022 | 0.054511 | 8.012219 |
| gru | 2 | 3 | 5.920561 | 0.038634 | 8.073826 |

## Giới hạn

- Chỉ dùng train/validation; test là exploratory test đã dùng nhiều vòng, không phải holdout độc lập.
- Một seed BO (42) và ngân sách hạn chế; không tuyên bố global optimum.
- Inference time là proxy: wall-time đánh giá validation trên mỗi sample hợp lệ, không phải benchmark latency độc lập.
- Multi-seed bị giới hạn theo tài nguyên (top 3 config x 3 seeds mặc định), không phải 5 x 5 như mô tả ban đầu.
- Cần future holdout mới và nhiều seed trước khi kết luận kiến trúc/tuning tổng quát.

## Chạy lại

```bash
uv pip install --python .../gru48venv/Scripts/python.exe optuna plotly
python scripts/bayesian_opt.py --model lstm --stage bo --n-trials 30
python scripts/bayesian_opt.py --model gru --stage bo --n-trials 30
python scripts/bayesian_opt.py --stage multiseed
python scripts/bayesian_opt.py --stage report
```
