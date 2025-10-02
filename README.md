# MeCeFO: Enhancing LLM Training Robustness via Fault-Tolerant Optimization

## 1.Throughput Experiment

### 1.1 installation

MeCeFO is well tested on docker image `nvcr.io/nvidia/pytorch:24.02-py3`, which contains `torch==2.3.0` and `flash-attn==2.4.2`, with the utilization of CUDA version 12.3.  The code of MeCeFO is based on HexiScale and Flashattention.

### 1.2 pretrain

#### Launch Processes with Torchrun

When all the machines have the same number of GPUs, launching by `torchrun` is a good choice. It is a standard way to launch the distributed system in this case. An example could be seen in `train_llama.sh`.

``` bash
torchrun $DISTRIBUTED_ARGS llama_train.py \
--model_size llama-1b \
--use-flash-attn \
--total-layer-num 24 \
--hetero_configs "[[1,1,1,1,1,1,1,1]]" \
--layer_partitions "[[3,3,3,3,3,3,3,3]]" \
--chunks 16  \
--global_bsz_size 512 \
--accum-iter 1 \
--run-iter 5 \
--display_one_pipeline \
--default_dp_type 'ddp' \
```

#### Launch Processes Independently

In the fault-tolerant training scenario, different machines have different numbers of processes to launch, and the only thing to do is to edit the `scripts/generate_hetero_scripts.sh`.

After editting the script, run the following commands to launch the program:

``` bash
bash scripts/generate_hetero_scripts.sh
bash scripts/batch_run_scripts.sh
```

## 2.Convergence Experiment

### 2.1 installation

The dependencies can be installed using the following command.

``` bash
pip install -r requirements.txt
```

### 2.2 pretrain

`pretrain_llama.py` is the main script for training LLaMA models on C4 with GaLore. An example could be seen in `train.sh`. To train LLaMA-1B model on C4 dataset, do the following:

``` bash
torchrun --standalone --nproc_per_node 8 pretrain_llama.py \
    --model_config configs/llama_1b.json \
    --lr 0.001 \
    --rank 128 \
    --batch_size 128 \
    --total_batch_size 1024 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --dtype bfloat16 \
    --eval_every 1000 \
    --beta1 0.9 \
    --optimizer adamw \
    --save_dir /data/checkpoint \
    --save_every 5000 \
    --grad_clipping 1.0 \
    --gradient_accumulation 1
```

