python ./scripts/run_benchmark.py \
  --config-path "unfixed_detect_score_multi_config.json" \
  --model-name "self_impl.MARS" \
  --model-hyper-params '{
    "d_model": 64, 
    "e_layers": 3, 
    "top_k": 4, 
    "batch_size": 64, 
    "lr": 0.0001, 
    "num_epochs": 15, 
    "seq_len": 100,
    "dropout": 0.15
  }' \
  --gpus 0 \
  --num-workers 4 \
  --timeout 60000 \
  --save-path "score/MARS"  

